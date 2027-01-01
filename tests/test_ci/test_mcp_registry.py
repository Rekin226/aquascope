"""The MCP Registry entry (#912) stays in step with the package it points at.

The registry lists `aquascope mcp` from `server.json` and proves we own the PyPI
package by finding `mcp-name: <name>` in the PyPI description (our README). A
release that bumps `pyproject.toml` but not `server.json`, or a README edit that
drops the line, makes the publish job fail after PyPI already has the release.
These checks catch both on the branch, with no network.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import aquascope

ROOT = Path(__file__).parents[2]
SERVER = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def _pyproject_version() -> str:
    match = re.search(r'^version\s*=\s*"([^"]+)"', PYPROJECT, re.MULTILINE)
    assert match, "no version line in pyproject.toml"
    return match.group(1)


def _mcp_extra() -> list[str]:
    match = re.search(r"^mcp\s*=\s*\[(.*?)\]", PYPROJECT, re.MULTILINE | re.DOTALL)
    assert match, "no mcp extra in pyproject.toml"
    return re.findall(r'"([^"]+)"', match.group(1))


def test_versions_match_the_package() -> None:
    version = _pyproject_version()
    assert version == aquascope.__version__
    assert SERVER["version"] == version, "bump server.json's version with the release"
    for package in SERVER["packages"]:
        assert package["version"] == version, "bump server.json's package version with the release"


def test_readme_carries_the_ownership_line() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The registry needs a boundary after the name (newline, space, tag or -->).
    assert re.search(rf"mcp-name: {re.escape(SERVER['name'])}(\s|<|-->)", readme), (
        "README.md must carry `<!-- mcp-name: " + SERVER["name"] + " -->` or the registry refuses the publish"
    )


def test_name_and_lengths_fit_the_schema() -> None:
    assert re.fullmatch(r"io\.github\.Rekin226/[a-zA-Z0-9._-]+", SERVER["name"])
    assert 1 <= len(SERVER["description"]) <= 100
    assert 1 <= len(SERVER.get("title", "x")) <= 100


def test_the_package_entry_starts_the_server() -> None:
    (package,) = SERVER["packages"]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == "aquascope"
    assert package["transport"] == {"type": "stdio"}
    assert [a["value"] for a in package["packageArguments"] if a["type"] == "positional"] == ["mcp"]


def test_the_client_installs_the_mcp_extra() -> None:
    """A bare `uvx aquascope mcp` stops with "needs the 'mcp' package", so the
    entry passes the extra's requirements to uvx with --with."""
    (package,) = SERVER["packages"]
    assert package["runtimeHint"] == "uvx"
    withs = [a["value"] for a in package["runtimeArguments"] if a.get("name") == "--with"]
    assert sorted(withs) == sorted(_mcp_extra()), "server.json --with list must equal the mcp extra"


def test_the_publish_job_runs_after_pypi() -> None:
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["mcp-registry"]
    assert job["needs"] == "publish"
    assert job["permissions"]["id-token"] == "write"
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert "mcp-publisher login github-oidc" in runs
    assert "releases/latest" not in runs, "pin mcp-publisher to a release tag"
    assert "${{" not in runs, "pass expressions through env, not inline in run"
