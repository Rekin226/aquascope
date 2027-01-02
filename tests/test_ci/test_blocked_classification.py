"""Dedicated tests for the blocked-collector classification (issue #897, steps 1-2).

The CI scripts under ``.github/scripts/`` are tooling, not an installed package, so they are
loaded by path with ``importlib`` the way ``test_collector_health.py`` does it. Each script
inserts its own directory into ``sys.path``, so their mutual ``from blocked_sources import ...``
resolves without packaging. The unique module names below keep these objects apart from the
``collector_health`` module ``test_collector_health.py`` registers. No test here touches the
network.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).parents[2] / ".github" / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def blocked():
    return _load("blocked_sources", "blocked_sources.py")


@pytest.fixture(scope="module")
def health():
    return _load("collector_health_897", "collector_health.py")


@pytest.fixture(scope="module")
def harvest():
    return _load("harvest_issues_897", "harvest_issues.py")


class _FakeCollector:
    """Stands in for a registry collector: returns ``result``, or raises ``error``."""

    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error

    def collect(self, **kwargs):
        if self.error is not None:
            raise self.error
        return self.result


class _HttpError(Exception):
    """An exception that carries the HTTP status the way httpx errors do."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _patch(monkeypatch, collector):
    import aquascope.registry

    monkeypatch.setattr(aquascope.registry, "build_collector", lambda *a, **k: collector)


# --- the blocked-sources list -------------------------------------------------------------


def test_blocked_source_list_matches_registry(blocked) -> None:
    from aquascope.registry import SOURCES

    assert blocked.BLOCKED_SOURCES, "the blocked list must not be empty"
    for key, entry in blocked.BLOCKED_SOURCES.items():
        assert key in SOURCES, f"{key} is blocked but not a registered source"
        assert entry.key == key
        assert entry.reason.strip(), f"{key} has no reason recorded"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry.recorded), f"{key}: {entry.recorded!r} is not YYYY-MM-DD"
        date.fromisoformat(entry.recorded)  # a real calendar date, not just digits


# --- is_blocked_failure, the pure classifier ----------------------------------------------


BLOCK_PAGE_SIGNATURES = ["Request Rejected"]

# Denial wording that also occurs in ordinary errors ("Access denied, check your
# API key", "see reference #12"), so it counts only with an HTML body or a
# 403/451 status (#920 review).
CONDITIONAL_SIGNATURES = [
    "support ID",
    "Just a moment",
    "Attention Required",
    "Access Denied",
    "Reference #",
]


@pytest.mark.parametrize("signature", BLOCK_PAGE_SIGNATURES)
def test_request_rejected_blocks_any_source(blocked, signature) -> None:
    text = f"HTTP error from the agency: {signature}. The collector code is untouched."
    assert blocked.is_blocked_failure(text, source="usgs") is True


@pytest.mark.parametrize("signature", CONDITIONAL_SIGNATURES)
def test_conditional_signature_plain_text_does_not_block(blocked, signature) -> None:
    # These are common words in ordinary errors: blocking on them alone hides
    # real failures as BLOCKED, and BLOCKED never fails the job.
    text = f"HTTP error from the agency: {signature}. The collector code is untouched."
    assert blocked.is_blocked_failure(text, source="usgs") is False


@pytest.mark.parametrize("signature", CONDITIONAL_SIGNATURES)
def test_conditional_signature_with_html_blocks(blocked, signature) -> None:
    text = f"<html><body>{signature}: the agency edge answered with a denial page.</body></html>"
    assert blocked.is_blocked_failure(text, source="usgs") is True


@pytest.mark.parametrize("signature", CONDITIONAL_SIGNATURES)
@pytest.mark.parametrize("status", [403, 451])
def test_conditional_signature_with_blocking_status_blocks(blocked, signature, status) -> None:
    text = f"The agency edge answered: {signature}."
    assert blocked.is_blocked_failure(text, source="usgs", status_code=status) is True


def test_expired_key_and_schema_change_stay_failures(blocked) -> None:
    # The maintainer's regression cases from the #920 review: an expired API key
    # and a schema change are denial wording on non-blocking statuses, so they
    # must stay failures instead of hiding as BLOCKED forever.
    assert (
        blocked.is_blocked_failure(
            "HTTPStatusError: 401 Unauthorized: Access denied, check your API key",
            source="usgs",
            status_code=401,
        )
        is False
    )
    assert (
        blocked.is_blocked_failure("ValueError: unexpected column in response, see reference #12", source="grdc")
        is False
    )


@pytest.mark.parametrize("status", [403, 451])
def test_403_or_451_with_html_is_blocked(blocked, status) -> None:
    text = "<html><head><title>Forbidden</title></head><body>blocked by the edge</body></html>"
    assert blocked.is_blocked_failure(text, source="usgs", status_code=status) is True


def test_403_without_html_is_not_blocked_for_unlisted_source(blocked) -> None:
    assert blocked.is_blocked_failure("Forbidden: token scope insufficient", source="usgs", status_code=403) is False


def test_listed_source_network_failure_is_blocked(blocked) -> None:
    assert blocked.is_blocked_failure("Connection refused", source="taiwan_wra_level") is True
    # The same failure on a source the list does not know stays a plain failure.
    assert blocked.is_blocked_failure("Connection refused", source="usgs") is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("KeyError: 'connection'", False),  # a KeyError is not a network refusal
        ("httpx.ConnectError: connection failed", True),
        ("httpx.ReadTimeout: timed out", True),
        ("httpx.RemoteProtocolError: peer closed", True),
        ("connection reset", True),
    ],
)
def test_listed_source_network_markers_stay_tight(blocked, text, expected) -> None:
    # The bare "connect"/"connection" substrings used to match, so a KeyError
    # whose message mentions a connection read as blocked (#920 review). Only
    # the exception names and the refusal phrases count now.
    assert blocked.is_blocked_failure(text, source="taiwan_wra_level") is expected


def test_listed_source_json_error_stays_fail(blocked) -> None:
    text = "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
    assert blocked.is_blocked_failure(text, source="taiwan_wra_level", status_code=200) is False


def test_404_stays_fail_for_listed_source(blocked) -> None:
    assert blocked.is_blocked_failure("HTTP 404: not found", source="taiwan_wra_level", status_code=404) is False


def test_blocked_is_a_status_but_never_a_failing_status(health) -> None:
    assert health.BLOCKED in health.STATUS_ORDER
    assert health.BLOCKED not in health.FAILING
    row = health.Outcome("eu_wfd", health.BLOCKED, 0, 0.1, "RuntimeError: Request Rejected")
    assert not row.failing


# --- collector_health: run_probe, main, format_summary, sync_issue ------------------------

WAF_ERROR = "Request Rejected: the agency's edge answered 403 to a GitHub runner."


def test_a_waf_rejection_is_blocked_not_failing(health, monkeypatch) -> None:
    _patch(monkeypatch, _FakeCollector(error=RuntimeError(WAF_ERROR)))
    outcome = health.run_probe("taiwan_wra_level", health.PROBES["taiwan_wra_level"])
    assert outcome.status == health.BLOCKED
    assert not outcome.failing


def test_main_exits_zero_and_prints_blocked(health, monkeypatch, capsys) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    _patch(monkeypatch, _FakeCollector(error=RuntimeError(WAF_ERROR)))
    code = health.main(["--source", "taiwan_wra_level", "--no-issue"])
    assert code == 0
    out = capsys.readouterr().out
    assert "BLOCKED" in out
    assert "**Blocked from runners**" in out


def _slow_collector():
    def slow(**kwargs):
        time.sleep(2)
        return [{"station_id": "x"}]

    class _Slow:
        collect = staticmethod(slow)

    return _Slow()


def test_a_listed_source_timeout_is_blocked(health, monkeypatch) -> None:
    _patch(monkeypatch, _slow_collector())
    probe = health.replace(health.PROBES["taiwan_wra_level"], timeout=1)
    outcome = health.run_probe("taiwan_wra_level", probe)
    assert outcome.status == health.BLOCKED
    assert not outcome.failing


def test_an_unlisted_source_timeout_stays_a_failure(health, monkeypatch) -> None:
    _patch(monkeypatch, _slow_collector())
    probe = health.replace(health.PROBES["usgs"], timeout=1)
    outcome = health.run_probe("usgs", probe)
    assert outcome.status == health.TIMEOUT
    assert outcome.failing


def test_a_403_html_exception_is_blocked_for_an_unlisted_source(health, monkeypatch) -> None:
    error = _HttpError("<html><body>403 forbidden by the agency edge</body></html>", 403)
    _patch(monkeypatch, _FakeCollector(error=error))
    outcome = health.run_probe("usgs", health.PROBES["usgs"])
    assert outcome.status == health.BLOCKED
    assert not outcome.failing


def test_format_summary_keeps_blocked_rows_out_of_the_table(health) -> None:
    blocked_row = health.Outcome("taiwan_wra_level", health.BLOCKED, 0, 0.2, f"RuntimeError: {WAF_ERROR}")
    outcomes = [blocked_row, health.Outcome("usgs", health.OK, 3, 0.1)]
    summary = health.format_summary(outcomes)
    assert "**Blocked from runners**" in summary
    table, blocked_section = summary.split("**Blocked from runners**")
    assert "taiwan_wra_level" not in table
    assert "taiwan_wra_level" in blocked_section
    assert "1 BLOCKED" in summary


def test_sync_issue_on_a_blocked_only_list_makes_no_gh_call(health, monkeypatch) -> None:
    gh = Mock()
    find = Mock(return_value=None)
    monkeypatch.setattr(health, "_gh", gh)
    monkeypatch.setattr(health, "find_open_issue", find)
    outcomes = [
        health.Outcome("taiwan_wra_level", health.BLOCKED, 0, 0.1, f"RuntimeError: {WAF_ERROR}"),
        health.Outcome("korea_wamis", health.BLOCKED, 0, 0.1, "TimeoutError: Connection reset by peer"),
    ]
    # sync_issue always does the read-only lookup for the rolling issue; the contract is
    # that a blocked row never reaches the write path (create/comment/close) and exits 0.
    assert health.sync_issue(outcomes) == 0
    gh.assert_not_called()


# --- harvest_issues: diagnose and the issue body ------------------------------------------


def test_diagnose_calls_a_waf_rejection_blocked(harvest) -> None:
    text = "HTTP 403 from the agency edge: Request Rejected, see the support ID."
    assert harvest.diagnose(text).startswith(harvest.BLOCKED_PREFIX)


def test_diagnose_calls_a_listed_source_network_error_blocked(harvest) -> None:
    assert harvest.diagnose("Connection refused", source="taiwan_wra_level").startswith(harvest.BLOCKED_PREFIX)


def test_diagnose_keeps_a_404_diagnosis(harvest) -> None:
    diagnosis = harvest.diagnose("HTTP 404: not found", source="taiwan_wra_level")
    assert diagnosis.startswith("HTTP 404")
    assert not diagnosis.startswith(harvest.BLOCKED_PREFIX)


def test_diagnose_leaves_an_unlisted_source_network_error_unblocked(harvest) -> None:
    diagnosis = harvest.diagnose("Connection refused", source="usgs")
    assert not diagnosis.startswith(harvest.BLOCKED_PREFIX)


def _health_json(tmp_path, sources) -> Path:
    path = tmp_path / "health.json"
    path.write_text(json.dumps({"run_at": "2026-12-31T00:00:00Z", "sources": sources}), encoding="utf-8")
    return path


def test_main_issue_body_for_a_blocked_source_drops_the_reproduce_advice(
    harvest, monkeypatch, tmp_path, capsys
) -> None:
    path = _health_json(
        tmp_path,
        [
            {
                "source": "taiwan_wra_level",
                "ok": False,
                "error": "Request Rejected by the agency edge",
                "n_stations": 0,
                "seconds": 0.5,
            }
        ],
    )
    monkeypatch.setattr(harvest, "find_open_issue", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["harvest_issues.py", str(path), "--dry-run"])
    assert harvest.main() == 0
    out = capsys.readouterr().out
    assert harvest.BLOCKED_PREFIX in out
    assert "Reproduce locally" not in out


def test_main_issue_body_for_a_404_still_carries_the_reproduce_advice(harvest, monkeypatch, tmp_path, capsys) -> None:
    path = _health_json(
        tmp_path,
        [
            {
                "source": "usgs",
                "ok": False,
                "error": "HTTP 404: not found",
                "n_stations": 0,
                "seconds": 0.5,
            }
        ],
    )
    monkeypatch.setattr(harvest, "find_open_issue", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["harvest_issues.py", str(path), "--dry-run"])
    assert harvest.main() == 0
    out = capsys.readouterr().out
    assert "Reproduce locally" in out
    assert harvest.BLOCKED_PREFIX not in out


# --- #920 review: wrapped retry errors and status recovery ---------------------------------


def _wrapped_status_error(status: int) -> RuntimeError:
    """What the retrying client raises after exhausting attempts: a bare
    RuntimeError whose __cause__ is the httpx error carrying the status."""
    err = RuntimeError(f"All 3 attempts failed for https://example.invalid/api (status {status})")
    err.__cause__ = _HttpError("httpx error", status)
    return err


def test_wrapped_403_blocks_every_listed_source(health, blocked, monkeypatch) -> None:
    # Every key in BLOCKED_SOURCES has a probe, and a wrapped 403 -- the status
    # on the __cause__, not on the RuntimeError itself -- reports BLOCKED for
    # all of them, never a failure.
    assert len(blocked.BLOCKED_SOURCES) == 10, "the blocked list grew or shrank; update this test"
    for source in blocked.BLOCKED_SOURCES:
        assert source in health.PROBES, f"{source} is blocked but has no probe"
        _patch(monkeypatch, _FakeCollector(error=_wrapped_status_error(403)))
        outcome = health.run_probe(source, health.PROBES[source])
        assert outcome.status == health.BLOCKED, f"{source} reported {outcome.status}"
        assert not outcome.failing, f"{source} is failing but BLOCKED is not a failure"


def test_wrapped_403_stays_a_failure_for_an_unlisted_source(health, monkeypatch) -> None:
    # A bare 403 without an HTML body stays a code/auth fault for a source
    # that is not listed as blocked.
    _patch(monkeypatch, _FakeCollector(error=_wrapped_status_error(403)))
    outcome = health.run_probe("usgs", health.PROBES["usgs"])
    assert outcome.status == health.FAIL
    assert outcome.failing


def test_wrapped_503_blocks_only_the_source_that_declares_it(health, monkeypatch) -> None:
    # taiwan_wra_fhy records blocking_status=503 (the FHY API answers 503 from
    # outside Taiwuan); 503 alone blocks no other source, listed or not.
    _patch(monkeypatch, _FakeCollector(error=_wrapped_status_error(503)))
    outcome = health.run_probe("taiwan_wra_fhy", health.PROBES["taiwan_wra_fhy"])
    assert outcome.status == health.BLOCKED
    assert not outcome.failing

    _patch(monkeypatch, _FakeCollector(error=_wrapped_status_error(503)))
    outcome = health.run_probe("taiwan_wra_level", health.PROBES["taiwan_wra_level"])
    assert outcome.status == health.FAIL
    assert outcome.failing

    _patch(monkeypatch, _FakeCollector(error=_wrapped_status_error(503)))
    outcome = health.run_probe("usgs", health.PROBES["usgs"])
    assert outcome.status == health.FAIL
    assert outcome.failing


def test_status_code_follows_the_cause_chain(health) -> None:
    # _status_code walks __cause__ up to five links: the retry wrapper carries
    # no status of its own, the httpx error underneath it does.
    assert health._status_code(_wrapped_status_error(403)) == 403
    assert health._status_code(_HttpError("x", 451)) == 451


def test_is_blocked_failure_from_text_with_recovered_status(blocked) -> None:
    # The harvest path: health.json carries no status field, so the status is
    # recovered from the failure text and passed in (harvest_issues.diagnose).
    # A listed source's wrapped 403 classifies; usgs does not.
    text = "All 3 attempts failed for https://example.invalid/api (status 403)"
    status = blocked.status_code_from_text(text)
    assert status == 403
    assert blocked.is_blocked_failure(text, source="south_africa_dws", status_code=status) is True
    assert blocked.is_blocked_failure(text, source="usgs", status_code=status) is False


def test_diagnose_prefixes_blocked_wrapped_errors(harvest) -> None:
    blocked_text = "All 3 attempts failed for https://example.invalid/api (status 403)"
    assert harvest.diagnose(blocked_text, source="south_africa_dws").startswith(harvest.BLOCKED_PREFIX)
    assert not harvest.diagnose(blocked_text, source="usgs").startswith(harvest.BLOCKED_PREFIX)

    fhy_text = "All 3 attempts failed for https://example.invalid/api (status 503)"
    assert harvest.diagnose(fhy_text, source="taiwan_wra_fhy").startswith(harvest.BLOCKED_PREFIX)
    assert not harvest.diagnose(fhy_text, source="usgs").startswith(harvest.BLOCKED_PREFIX)


def test_status_code_from_text_sanity(blocked) -> None:
    assert blocked.status_code_from_text("HTTP 403") == 403
    assert blocked.status_code_from_text("(status 403)") == 403
    assert blocked.status_code_from_text("status_code=403") == 403
    # The word-boundary guard: a class name is not a status.
    assert blocked.status_code_from_text("HTTPStatusError: 401") is None
    assert blocked.status_code_from_text("") is None
