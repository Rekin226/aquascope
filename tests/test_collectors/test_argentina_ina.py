"""Tests for the Argentina INA collector (mocked HTTP)."""

from unittest.mock import MagicMock

import pytest

from aquascope.collectors.argentina_ina import ArgentinaINACollector
from aquascope.collectors.base import CollectorError

STATION = {"id": 19, "nombre": "Corrientes", "geom": {"coordinates": [-58.8388696, -27.46364349]}}


def _series(series_id, procedure_id):
    return {"id": series_id, "var": {"id": 2}, "procedimiento": {"id": procedure_id}, "estacion": STATION}


def _collect(client):
    return ArgentinaINACollector(client=client).collect(station_id="19", start="2026-12-25", end="2026-12-31")


def test_uses_observed_series_and_skips_missing_values():
    client = MagicMock()
    client.get_json.side_effect = [
        {"rows": [_series(1540, 4), _series(19, 1)]},
        [
            {"timestart": "2026-12-30T03:00:00.000Z", "valor": None},
            {"timestart": "2026-12-31T03:00:00.000Z", "valor": 8.38},
        ],
    ]
    records = _collect(client)
    assert [r.water_level for r in records] == [8.38]
    assert records[0].location.latitude == pytest.approx(-27.46364349)
    assert client.get_json.call_args.kwargs["params"]["series_id"] == 19


def test_no_observed_series_returns_empty():
    client = MagicMock()
    client.get_json.return_value = {"rows": [_series(1540, 4)]}
    assert _collect(client) == []


def test_request_failure_raises_collector_error():
    client = MagicMock()
    client.get_json.side_effect = RuntimeError("boom")
    with pytest.raises(CollectorError):
        _collect(client)


def test_collects_daily_mean_discharge():
    client = MagicMock()
    discharge = {**_series(26616, 1), "var": {"id": 40}}
    client.get_json.side_effect = [
        {"rows": [discharge]},
        [{"timestart": "2026-12-30T03:00:00.000Z", "valor": 47850.6}],
    ]
    records = _collect(client)
    assert [r.discharge_cms for r in records] == [47850.6]


def test_non_public_station_returns_empty():
    client = MagicMock()
    private = {**_series(19, 1), "estacion": {**STATION, "public": False}}
    client.get_json.side_effect = [
        {"rows": [private]},
        [{"timestart": "2026-12-31T03:00:00.000Z", "valor": 8.38}],
    ]
    assert _collect(client) == []
