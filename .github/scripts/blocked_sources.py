"""The single source of truth for sources whose agency blocks GitHub runners.

Some water-data agencies answer requests from outside their own region with a
WAF rejection instead of data: an F5 "Request Rejected" page, a Cloudflare
challenge, an Akamai "Access Denied", or a bare 403. The collector's code is
fine; the sweep and the harvest just cannot reach the agency from a shared
runner. This module records those sources -- one entry per agency host, with
the short reason and the ISO date it was recorded -- and gives both scripts
one place to classify a failure as "blocked from runners" instead of "broken
collector":

* ``.github/scripts/collector_health.py`` reports a ``BLOCKED`` outcome
  (never a failing one) when the failure response text or status says the
  agency answered with a rejection.
* ``.github/scripts/harvest_issues.py`` writes a "Blocked, not broken"
  diagnosis and issue body, and drops the "fix the URL" reproduce command.

Keep the list honest: a source belongs here only when the agency itself
refuses non-local runners. A retired URL, a changed schema or a parser bug is
a code fault and must stay a failure, even for a listed source. Stdlib only,
Python 3.10+.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# The opendata.wra.gov.tw firewall has rejected GitHub runners since 2026-11-30
# ("Request Rejected", then dropped connections) while the same calls pass from
# Taiwan (#844). One host, five feeds, one reason.
_WRA_HOST = 'the opendata.wra.gov.tw host rejects non-Taiwan runners with an F5 "Request Rejected" page (#844)'


@dataclass(frozen=True)
class BlockedSource:
    """One agency host that answers non-local runners with a rejection."""

    key: str  # source key in aquascope.registry.SOURCES
    reason: str  # why the agency answers a rejection, in one line
    recorded: str  # ISO date (YYYY-MM-DD) the block was first recorded
    blocking_status: int | None = None  # a status that blocks this source on its own (e.g. 503)


BLOCKED_SOURCES: dict[str, BlockedSource] = {
    entry.key: entry
    for entry in (
        BlockedSource("taiwan_wra_level", _WRA_HOST, "2026-11-30"),
        BlockedSource("taiwan_wra_reservoir", _WRA_HOST, "2026-11-30"),
        BlockedSource("taiwan_wra_groundwater", _WRA_HOST, "2026-11-30"),
        BlockedSource("taiwan_wra_groundwater_daily",
                      "the WRA groundwater query host answers 403 outside Taiwan", "2026-11-30"),
        BlockedSource("taiwan_wra_fhy",
                      "the FHY API answers 503 from outside Taiwan", "2026-11-30", blocking_status=503),
        BlockedSource("taiwan_datagov",
                      "data.gov.tw river level is served from opendata.wra.gov.tw, "
                      "which rejects non-Taiwan runners (#844)", "2026-11-30"),
        BlockedSource("south_africa_dws", "the DWS host answers 403 outside South Africa", "2026-12-31"),
        BlockedSource("eu_wfd", "the EEA DiscoData host answers 403 outside the EU", "2026-12-31"),
        BlockedSource("korea_wamis", "the WAMIS host drops connections from outside Korea", "2026-12-31"),
        BlockedSource("india_wris", "the WRIS host is often unreachable from non-Indian runners", "2026-12-31"),
    )
}


def blocked_entry(key: str) -> BlockedSource | None:
    """The recorded entry for ``key``, or ``None`` when the source is not listed."""
    return BLOCKED_SOURCES.get(key)


def is_blocked_source(key: str) -> bool:
    """Whether ``key`` is a recorded blocked source."""
    return key in BLOCKED_SOURCES


# Signatures of the rejection pages the agencies' edges serve instead of data.
# Matched case-insensitively against the failure text.
#
# "Request Rejected" is specific to the F5 block page, so it counts on its own,
# for any source, whatever the status.
_BLOCK_PAGE_SIGNATURES = (
    "request rejected",  # F5 / BIG-IP block pages
)

# Denial wording that also occurs in ordinary failures -- "Access denied, check
# your API key" on an expired key, "see reference #12" in a schema error -- so
# it counts only when the failure also looks like an edge denial: an HTML body
# or a 403/451 status.
_CONDITIONAL_SIGNATURES = (
    "support id",  # the F5 page's trace id ("support ID is: ...")
    "just a moment",  # Cloudflare's challenge title
    "attention required",  # Cloudflare's block page title
    "access denied",  # Akamai and other edge denials
    "reference #",  # Akamai's denial reference ("Reference #18.xxxx")
)

# Markers of an HTML body where the collector asked for JSON: an edge denial
# page rather than the API's own error shape.
_HTML_MARKERS = ("<html", "text/html", "<!doctype")

# Statuses that mean "the edge refused you" rather than "the resource is gone".
_BLOCKING_STATUS = (403, 451)

# A status carried as free text, e.g. "... (status 403)", "status_code=403" or
# "HTTP 403". The word boundary keeps "HTTPStatusError: 401" from matching.
_STATUS_RE = re.compile(r"\b(?:status(?:_?code|\s+code)?|HTTP)\b\s*[:=]?\s*(\d{3})\b", re.IGNORECASE)

# Failure-text markers of a network-level answer: how an agency's edge refuses
# a runner it does not serve, before any HTTP response exists. The connect
# markers name the exception types and the two refusal phrases, not the bare
# substrings "connect"/"connection", so a KeyError whose message happens to
# mention a connection stays a code fault.
_NETWORK_MARKERS = (
    "timeout",
    "timed out",
    "connecterror",
    "connecttimeout",
    "readtimeout",
    "remoteprotocolerror",
    "connection refused",
    "connection reset",
    "refused",
    "unreachable",
    "reset by peer",
    "dropped",
    "network",
    "getaddrinfo",
    "name resolution",
    "temporarily failed",
)


def is_network_failure(text: str) -> bool:
    """Whether the failure text reads as a network-level refusal, not a code fault."""
    low = (text or "").lower()
    return any(marker in low for marker in _NETWORK_MARKERS)


def is_blocked_failure(text: str, *, source: str = "", status_code: int | None = None) -> bool:
    """Classify a failure response as an agency block rather than a code fault.

    Rules, in order:

    1. The F5 "Request Rejected" signature is specific to the block page, so it
       means the agency answered with a block for any source, whatever the
       status.
    2. A 403/451 with an HTML body is an edge denial; for a listed source even
       a bare 403/451 counts, whatever the body, and a source may declare its
       own blocking status (taiwan_wra_fhy's 503) that counts the same way.
    3. Denial wording shared with ordinary failures ("Access Denied", "support
       ID", "Just a moment", "Attention Required", "Reference #") counts only
       when the failure also looks like an edge denial: an HTML body or a
       403/451 status. An expired key ("Access denied, check your API key" on
       a 401) or a schema change ("see reference #12") stays a code fault.
    4. For a listed source, a network-level failure (timeout, connection
       refused, dropped connection) is how the agency answers runners outside
       its region. Bare "connect"/"connection" substrings no longer count, so
       a KeyError whose message mentions a connection stays a code fault.

    A plain 404, a JSON parse error with no block marker, or any other failure
    stays a code fault -- for listed sources too.
    """
    low = (text or "").lower()
    if any(signature in low for signature in _BLOCK_PAGE_SIGNATURES):
        return True
    # The statuses that count as an edge denial for this source: the shared
    # 403/451, plus any status the source itself declares as its blocker.
    entry = blocked_entry(source)
    blocking = _BLOCKING_STATUS
    if entry is not None and entry.blocking_status is not None:
        blocking = _BLOCKING_STATUS + (entry.blocking_status,)
    if status_code in blocking and (is_blocked_source(source) or any(m in low for m in _HTML_MARKERS)):
        return True
    if any(signature in low for signature in _CONDITIONAL_SIGNATURES):
        if any(marker in low for marker in _HTML_MARKERS) or status_code in blocking:
            return True
    return is_blocked_source(source) and is_network_failure(low)


def status_code_from_text(text: str | None) -> int | None:
    """Recover an HTTP status from free text like "... (status 403)" or "HTTP 503".

    Returns ``None`` when the text carries no recognisable status; the pattern is
    deliberately narrow so "HTTPStatusError: 401" stays ``None``. Stdlib only.
    """
    match = _STATUS_RE.search(text or "")
    return int(match.group(1)) if match else None
