"""Recorded Hydrocron responses, shared cache and CPython/browser error parity."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from aquascope.hydrocron import ENDPOINT, swot_observations
from aquascope.utils.http_client import CachedHTTPClient, _EmscriptenResponse

FIXTURES = Path(__file__).parent / "fixtures/hydrocron"
REACH = {"feature_id": "63470800171", "start_time": "2024-07-01T00:00:00Z", "end_time": "2024-07-26T00:00:00Z"}
LAKE = {**REACH, "feature": "PriorLake", "feature_id": "6350036102"}


def response(name, browser=False, status=200):
    text = (FIXTURES / f"{name}.json").read_text()
    headers = {"content-type": "application/json"}
    if browser:
        return _EmscriptenResponse(status, headers, text, ENDPOINT)
    return httpx.Response(status, headers=headers, text=text, request=httpx.Request("GET", ENDPOINT))


@pytest.fixture
def client(tmp_path):
    with CachedHTTPClient(cache_dir=tmp_path, retries=1) as client:
        client._client.close()
        client._client = MagicMock()
        yield client


@pytest.mark.parametrize("browser", [False, True])
@pytest.mark.parametrize("query,name,count,wse,flag,area", [
    (REACH, "reach", 3, 487.9559, "2", None), (LAKE, "lake", 4, 260.931, "0", 0.60781),
])
def test_recorded_response(client, browser, query, name, count, wse, flag, area):
    client._client.get.return_value = response(name, browser)
    result = swot_observations(**query, client=client)
    assert result["status"] == "ok"
    assert len(result["observations"]) == count
    row = result["observations"][0]
    assert row["wse"] == wse
    assert row["quality_flag"] == flag
    assert row["area_total"] == area
    assert row["time"] == ("2024-07-03T15:04:18Z" if name == "reach" else "2024-07-02T15:04:57Z")
    assert row["units"] == {"wse": "m", "wse_uncertainty": "m", "area_total": None if name == "reach" else "km^2"}
    assert row["wse_uncertainty"] == (0.11338 if name == "reach" else 0.013)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    params = client._client.get.call_args.kwargs["params"]
    assert params["compact"] == "false"
    assert params["collection_name"].endswith("_D")
    assert "dschg" not in params["fields"]
    assert client._client.get.call_args.kwargs["headers"] == {"Accept": "application/json"}
    assert swot_observations(**query, client=client) == result
    assert client._client.get.call_count == 1


@pytest.mark.parametrize("browser", [False, True])
def test_recorded_no_observations_is_not_a_transport_failure(client, browser):
    client._client.get.return_value = response("empty", browser, 400)
    query = {**REACH, "start_time": "2024-07-04T00:00:00Z", "end_time": "2024-07-04T01:00:00Z"}
    result = swot_observations(**query, client=client)
    assert result["status"] == "no_observations"
    assert result["observations"] == []
    assert not list(client.cache_dir.glob("*.json"))  # HTTP errors are not cached.


@pytest.mark.parametrize("changed", [{"feature": "Node"}, {"feature_id": 63470800171}, {"feature_id": "123"},
    {"start_time": "2024-02-30T00:00:00Z"}, {"start_time": "bad"}, {"start_time": "2025-01-01T00:00:00Z"}])
def test_invalid_query_does_not_fetch(client, changed):
    with pytest.raises(ValueError):
        swot_observations(**{**REACH, **changed}, client=client)
    client._client.get.assert_not_called()


@pytest.mark.parametrize("value,expected", [("-999999999999.0", None), ("", None), ("NaN", None),
    (True, None), (None, None), ("-12.5", -12.5)])
def test_fill_values_and_missing_date(client, value, expected):
    payload = json.loads((FIXTURES / "reach.json").read_text())
    payload["results"]["geojson"]["features"][0]["properties"].update(wse=value, time_str="no_data")
    client.get_json = MagicMock(return_value=payload)
    row = swot_observations(**REACH, client=client)["observations"][0]
    assert row["wse"] == expected
    assert row["time"] is None
    assert row["quality_flag"] == "2"


@pytest.mark.parametrize("browser", [False, True])
@pytest.mark.parametrize("status,body", [(503, '{"error":"unavailable"}'), (400, '{"error":"bad fields"}'),
    (400, '{"error":"400: Results with the specified Feature ID 11111111111 were not found"}'), (400, '[]')])
def test_other_http_errors_propagate_and_can_be_retried(client, browser, status, body):
    if browser:
        error = _EmscriptenResponse(status, {}, body, ENDPOINT)
    else:
        error = httpx.Response(status, text=body, request=httpx.Request("GET", ENDPOINT))
    client._client.get.side_effect = [error, response("reach", browser)]
    with pytest.raises(RuntimeError):
        swot_observations(**REACH, client=client)
    assert swot_observations(**REACH, client=client)["status"] == "ok"


def test_empty_geojson_and_malformed_responses(client):
    client.get_json = MagicMock(return_value={"results": {"geojson": {"type": "FeatureCollection", "features": []}}})
    assert swot_observations(**REACH, client=client)["status"] == "no_observations"
    for payload in [{}, {"results": None}, json.loads((FIXTURES / "lake.json").read_text())]:
        client.get_json.return_value = payload
        with pytest.raises(ValueError):
            swot_observations(**REACH, client=client)


def test_compact_response_is_rejected(client):
    payload = json.loads((FIXTURES / "reach.json").read_text())
    payload["results"]["geojson"]["features"][0]["properties"]["time_str"] = ["2024-07-03T15:04:18Z"]
    client.get_json = MagicMock(return_value=payload)
    with pytest.raises(ValueError, match="response format"):
        swot_observations(**REACH, client=client)
