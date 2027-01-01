"""Singapore NEA v2 rainfall. Synthetic fixtures follow the public response shape."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from unittest.mock import Mock, call

import pytest

from aquascope.collectors import CollectorError, SingaporeNEACollector
from aquascope.registry import SOURCES, build_collector
from aquascope.schemas.water_data import ClimateReading, DataSource, Quality

WEST = {"id": "A", "name": "West", "location": {"latitude": 1.3, "longitude": 103.7}}
EAST = {"id": "B", "name": "East", "location": {"latitude": 1.4, "longitude": 103.9}}
BOX = (103.65, 1.25, 103.75, 1.35)


def _page(timestamp="2025-01-10T12:00:00+08:00", *, stations=(WEST, EAST), values=(("B", 0), ("A", 0.612)), token=None):
    data = {
        "stations": list(stations),
        "readings": [{"timestamp": timestamp, "data": [{"stationId": sid, "value": v} for sid, v in values]}],
        "readingType": "TB1 Rainfall 5 Minute Total F",
        "readingUnit": "mm",
    }
    if token:
        data["paginationToken"] = token
    return {"code": 0, "data": data, "errorMsg": ""}


def _collector(*pages):
    client = Mock()
    client.get_json.side_effect = pages
    return SingaporeNEACollector(client=client)


def test_latest_preserves_precision_zero_and_local_offset():
    collector = _collector(_page())
    records = collector.collect()
    collector.client.get_json.assert_called_once_with("rainfall", params={}, headers=None)
    assert len(records) == 2
    west, east = sorted(records, key=lambda x: x.station_id)
    assert isinstance(west, ClimateReading)
    assert west.source == DataSource.SINGAPORE_NEA
    assert (west.station_id, west.station_name, west.location.longitude) == ("A", "West", 103.7)
    assert (west.parameter, west.value, west.unit) == ("rainfall_mm", 0.612, "mm")
    assert west.sample_datetime.isoformat() == "2025-01-10T12:00:00+08:00"
    assert west.quality == Quality.UNKNOWN
    assert (east.station_name, east.value) == ("East", 0)


def test_adjacent_singapore_days_preserve_each_value_across_local_midnight():
    # Both gauges have the same total. Only comparing individual observations
    # detects a transposition or a midnight reading shifted to the UTC date.
    before, after = "2025-01-10T23:55:00+08:00", "2025-01-11T00:00:00+08:00"
    day1 = _page(before, values=(("A", 0), ("B", 0.4)))
    day2 = _page(after, values=(("A", 0.4), ("B", 0)))
    collector = _collector(day1, day1, day2)
    first = collector.collect(start_date="2025-01-10")
    both = collector.collect(start_date="2025-01-10", end_date="2025-01-11")
    assert len(first) == 2 and first == both[:2]
    assert [(r.station_id, r.sample_datetime.isoformat(), r.value) for r in both] == [
        ("A", before, 0),
        ("B", before, 0.4),
        ("A", after, 0.4),
        ("B", after, 0),
    ]


def test_day_includes_every_page_and_uses_its_own_stations():
    # The first page in the 2025-01-10 response omits a station seen on later pages.
    collector = _collector(
        _page(stations=(EAST,), values=(("B", 2),), token="next/="),
        _page("2025-01-10T11:55:00+08:00"),
        _page("2025-01-11T00:00:00+08:00", values=(("A", 0),)),
    )
    records = collector.collect(start_date="2025-01-10", end_date="2025-01-11", bbox=BOX)
    assert [(r.station_name, r.value) for r in records] == [("West", 0.612), ("West", 0)]
    assert [r.sample_datetime.day for r in records] == [10, 11]
    assert collector.client.get_json.call_args_list == [
        call("rainfall", params={"date": "2025-01-10"}, headers=None),
        call("rainfall", params={"date": "2025-01-10", "paginationToken": "next/="}, headers=None),
        call("rainfall", params={"date": "2025-01-11"}, headers=None),
    ]


def test_single_date_and_station_keep_older_timestamps_in_order():
    collector = _collector(
        _page("2017-01-01T23:59:59+08:00", token="older"),
        _page("2017-01-01T23:54:59+08:00"),
    )
    records = collector.collect(start_date="2017-01-01", station_id="B")
    assert [r.station_id for r in records] == ["B", "B"]
    assert records[0].sample_datetime == datetime.fromisoformat("2017-01-01T23:54:59+08:00")
    assert records[1].sample_datetime - records[0].sample_datetime == timedelta(minutes=5)


def test_invalid_and_absent_readings_are_not_dry_intervals():
    values = (("A", None), ("A", -1), ("A", float("nan")), ("A", float("inf")), ("A", False), ("B", 0))
    observed = _collector(_page(values=values)).collect()
    assert [(r.station_id, r.value) for r in observed] == [("B", 0)]
    empty = _page()
    empty["data"]["readings"] = []
    assert _collector(empty).collect() == []


def test_station_catalog_is_the_latest_snapshot():
    collector = _collector(_page(), _page())
    assert collector.stations(variable="discharge") == []
    collector.client.get_json.assert_not_called()
    stations = collector.stations(variable="precipitation", bbox=BOX)
    assert len(stations) == 1
    assert stations[0].station_id == "A"
    assert stations[0].variables == ("precipitation",)
    assert stations[0].country == "SGP"
    assert stations[0].source == "singapore_nea"
    assert len(collector.stations(max_items=1)) == 1


@pytest.mark.parametrize("start, end", [("2025-03-01", "2025-02-28"), ("2025-02-29", None)])
def test_bad_dates_fail_before_network_io(start, end):
    collector = _collector()
    with pytest.raises(ValueError):
        collector.collect(start_date=start, end_date=end)
    collector.client.get_json.assert_not_called()


def test_failure_on_next_page_cannot_be_mistaken_for_a_complete_day():
    collector = _collector(_page(token="next"), RuntimeError("offline"))
    with pytest.raises(CollectorError, match="offline") as err:
        collector.collect(start_date="2025-01-10")
    assert err.value.source == "singapore_nea"
    assert err.value.url.endswith("/rainfall")


def test_repeated_cursor_is_a_hard_failure():
    collector = _collector(_page(token="same"), _page(token="same"))
    with pytest.raises(CollectorError, match="paginationToken"):
        collector.collect(start_date="2025-01-10")


@pytest.mark.parametrize("bad", [None, {"code": 17, "errorMsg": "Data not found"}, {"code": 0, "data": {}}])
def test_bad_response_is_not_empty(bad):
    with pytest.raises(CollectorError):
        _collector(bad).collect()


def test_unexpected_units_are_not_published_as_mm():
    payload = _page()
    payload["data"]["readingUnit"] = "mm/h"
    with pytest.raises(CollectorError):
        _collector(payload).collect()


def test_registry_and_optional_header():
    source = SOURCES["singapore_nea"]
    assert source.redistributable and not source.requires_api_key
    assert "https://data.gov.sg/open-data-licence" in source.attribution
    collector = build_collector("singapore_nea", api_key="example")
    assert isinstance(collector, SingaporeNEACollector)
    client = collector.client
    assert client.rate_limiter.max_calls == 6 and client.rate_limiter.period == 10
    client.get_json = Mock(return_value=_page())
    collector.collect()
    client.get_json.assert_called_once_with("rainfall", params={}, headers={"x-api-key": "example"})


def test_cli_filters_reach_the_collector(monkeypatch):
    from aquascope.cli import main

    collector = _collector(_page())
    saved = Mock(return_value="rain.json")
    monkeypatch.setattr("aquascope.registry.build_collector", lambda *a, **k: collector)
    monkeypatch.setattr("aquascope.utils.storage.save_records", saved)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aquascope",
            "collect",
            "--source",
            "singapore_nea",
            "--station-id",
            "A",
            "--start-date",
            "2025-01-10",
            "--end-date",
            "2025-01-10",
            "--bbox",
            "103.65,1.25,103.75,1.35",
        ],
    )
    main()
    assert collector.client.get_json.call_args.kwargs["params"] == {"date": "2025-01-10"}
    assert [record.station_id for record in saved.call_args.args[0]] == ["A"]


def test_cli_explains_a_reversed_date_range(monkeypatch, caplog):
    from aquascope.cli import main

    collector = _collector()
    monkeypatch.setattr("aquascope.registry.build_collector", lambda *a, **k: collector)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aquascope",
            "collect",
            "--source",
            "singapore_nea",
            "--start-date",
            "2025-01-11",
            "--end-date",
            "2025-01-10",
        ],
    )
    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "start_date must be on or before end_date" in caplog.text
    collector.client.get_json.assert_not_called()


def test_date_without_start_and_missing_metadata():
    # A reading still has a useful gauge ID when a page omits its coordinates.
    payload = _page(stations=({"id": "A", "name": "West"},), values=(("A", 0.1),))
    collector = _collector(payload, payload)
    (record,) = collector.collect(end_date="2025-01-10")
    assert collector.client.get_json.call_args.kwargs["params"] == {"date": "2025-01-10"}
    assert (record.station_name, record.station_id, record.location) == ("West", "A", None)
    assert collector.collect(bbox=BOX) == []


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("readingType", "TB1 Rainfall 15 Minute Total F"),
        ("stations", [None]),
        ("readings", [{"timestamp": "2025-01-10T00:00:00+08:00", "data": [None]}]),
        ("readings", [{"timestamp": "2025-01-10T00:00:00", "data": [{"stationId": "A", "value": 0}]}]),
    ],
)
def test_malformed_page_cannot_masquerade_as_five_minute_rainfall(key, bad):
    payload = _page()
    payload["data"][key] = bad
    with pytest.raises(CollectorError):
        _collector(payload).collect()


def test_explorer_click_fetches_one_snapshot_without_implying_a_daily_total(monkeypatch):
    from aquascope import explore

    midnight = "2025-01-11T00:00:00+08:00"
    collector = _collector(_page(midnight))
    monkeypatch.setattr(explore, "build_collector", lambda source: collector)
    store = {}
    result = explore.analyze_station("singapore_nea", "A", years=10, store=store)
    assert result["n"] == 1
    assert result["variable"] == "precipitation"
    assert result["series"]["v"] == [0.612]
    assert "latest five-minute rainfall" in result["fetch_note"]
    assert midnight in result["fetch_note"]
    assert result["series"]["t"] == ["2025-01-11"]
    assert midnight in explore.to_csv(result, series=store["series"])
    assert result["requested"]["years"] is None
    collector.client.get_json.assert_called_once_with("rainfall", params={}, headers=None)


def test_explorer_does_not_fetch_rain_for_a_discharge_request(monkeypatch):
    from aquascope import explore

    collector = _collector()
    monkeypatch.setattr(explore, "build_collector", lambda source: collector)
    result = explore.fetch_series("singapore_nea", "A", variable="discharge")
    assert result["series"] is None
    collector.client.get_json.assert_not_called()
