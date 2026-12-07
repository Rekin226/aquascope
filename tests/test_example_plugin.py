"""The example plugin in ``examples/plugin-template/`` follows the plugin contract (#55).

The example is imported from its folder, not installed, and every HTTP call is replaced
by a fixed SMHI response, so these tests need no network. They fail when a change to the
plugin contract (discovery, ``SourceMeta`` or ``build_collector()``) breaks the example
that the guide ``docs/guides/publishing_a_plugin.md`` tells people to copy.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aquascope import discovery_plugin_collector, registry
from aquascope.registry import SOURCES, build_collector

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "plugin-template"

# The real header of station 2357 (Abisko), fetched 2026-12-06, with a few daily rows.
ARCHIVE_CSV = """Stationsnamn;StationsId;Stationsnät;Stationens latitud;Stationens longitud
ABISKO;2357;SMHIs stationsnät;68.1936;19.9859

Parameternamn;Enhet
Vattenföring (Dygn);m³/s

Datum (svensk sommartid);Vattenföring (Dygn);Kvalitet;;
2026-12-01;46.1;O;;;Tidsperiod (fr.o.m.) = 1983-12-31
2026-12-02;;O;;;Tidsperiod (t.o.m.) = 2026-12-05
2026-12-03;45.8;O;
2026-12-05;45.2;O;
"""


@pytest.fixture
def example(monkeypatch):
    """Import the example package from its folder."""
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    import aquascope_smhi_example

    yield aquascope_smhi_example
    for name in [m for m in sys.modules if m.startswith("aquascope_smhi_example")]:
        del sys.modules[name]


@pytest.fixture
def clean_registry():
    sources_before = dict(SOURCES)
    plugins_before = dict(registry._PLUGIN_COLLECTORS)
    yield
    SOURCES.clear()
    SOURCES.update(sources_before)
    registry._PLUGIN_COLLECTORS.clear()
    registry._PLUGIN_COLLECTORS.update(plugins_before)


def _entry_point(name, value):
    ep = MagicMock()
    ep.name = name
    ep.load.return_value = value
    return ep


def test_pyproject_declares_the_entry_point():
    text = (EXAMPLE_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert '[project.entry-points."aquascope.collectors"]' in text
    assert 'smhi_example = "aquascope_smhi_example:PLUGIN"' in text


def test_discovery_accepts_the_example(monkeypatch, example):
    ep = _entry_point("smhi_example", example.PLUGIN)
    monkeypatch.setattr(discovery_plugin_collector, "entry_points", lambda *, group: [ep])

    found = discovery_plugin_collector.discover_collectors()

    assert list(found) == ["smhi_example"]
    assert found["smhi_example"]["collector"] is example.SMHIDischargeCollector


def test_example_becomes_a_source(monkeypatch, example, clean_registry):
    monkeypatch.setattr(registry, "discover_collectors", lambda: {"smhi_example": example.PLUGIN})
    registry.register_plugin_sources()

    meta = SOURCES["smhi_example"]
    assert meta.key == "smhi_example"
    assert meta.country == "SWE"
    assert meta.variables == ("discharge",)
    assert isinstance(build_collector("smhi_example"), example.SMHIDischargeCollector)


def test_collect_parses_the_archive(example):
    collector = example.SMHIDischargeCollector()
    collector.client = MagicMock()
    collector.client.get_text.return_value = ARCHIVE_CSV

    readings = collector.collect(last_days=None)

    collector.client.get_text.assert_called_once_with("parameter/1/station/2357/period/corrected-archive/data.csv")
    assert [r.discharge_cms for r in readings] == [46.1, 45.8, 45.2]  # the empty day is dropped
    assert readings[0].station_name == "ABISKO"
    assert readings[-1].reading_datetime.isoformat() == "2026-12-05T00:00:00+00:00"


def test_last_days_keeps_the_recent_values(example):
    collector = example.SMHIDischargeCollector()
    collector.client = MagicMock()
    collector.client.get_text.return_value = ARCHIVE_CSV

    readings = collector.collect(station_id="2357", last_days=3)

    assert [r.discharge_cms for r in readings] == [45.8, 45.2]


def test_stations_reads_the_catalog(example):
    collector = example.SMHIDischargeCollector()
    collector.client = MagicMock()
    collector.client.get_json.return_value = {
        "station": [
            {"key": "2357", "id": 2357, "name": "ABISKO", "latitude": 68.35, "longitude": 18.81, "active": True},
            {"key": "1", "id": 1, "name": "SOUTH", "latitude": 55.6, "longitude": 13.0, "active": False},
        ]
    }

    north = collector.stations(bbox=(10.0, 65.0, 25.0, 70.0))

    assert [s.station_id for s in north] == ["2357"]
    assert north[0].source == "smhi_example"
    assert collector.stations(variable="precipitation") == []
