"""Tests for the Brazil ANA RNQA annual-summary collector.

HTTP is mocked and the payloads are shaped like the public SNIRH
``Indicadores_Qualidade_v31072023`` FeatureServer layers (wide
``MED_/MIN_/MAX_YYYY`` columns, one row per station). No network calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from aquascope.collectors.base import CollectorError
from aquascope.collectors.brazil_ana_rnqa import (
    FEATURE_SERVER,
    LAYERS,
    PAGE_SIZE,
    BrazilANARNQACollector,
    _split_station_codes,
)
from aquascope.schemas.water_data import DataSource, WaterQualityAnnualSummary


def _feature(code, **extra):
    attrs = {
        "CDESTACAO": code,
        "SGUF": "RS",
        "ENTIDADE": "FEPAM",
        "CORPODAGUA": "Lagoa Mirim",
        "AMBIENTE": 2,
        "LATITUDE": -32.5,
        "LONGITUDE": -53.3,
    }
    attrs.update(extra)
    return {"attributes": attrs}


DO_PAGE = {
    "features": [
        _feature("88045000", MED_2019=9.83, MED_2020=8.758, MIN_2020=4.47, MAX_2020=10.53),
        _feature("88027000 ou GER69", MED_2020=7.4),
        _feature(None, MED_2020=1.0),  # no station code: skipped
        _feature("88150800", MED_2020=None, MIN_2020=None, MAX_2020=None),  # no values at all
    ]
}


class TestStationCodes:
    def test_single_code(self):
        assert _split_station_codes("88045000") == ("88045000", [])

    def test_combined_codes_keep_first_as_id(self):
        assert _split_station_codes("88027000 ou GER69") == ("88027000", ["GER69"])

    def test_blank_is_none(self):
        assert _split_station_codes("  ") is None
        assert _split_station_codes(None) is None


class TestNormalise:
    def setup_method(self):
        self.collector = BrazilANARNQACollector(client=MagicMock())
        self.raw = [{"parameter": "DO", "attributes": f["attributes"]} for f in DO_PAGE["features"]]

    def test_unpivots_to_one_row_per_station_parameter_year(self):
        records = self.collector.normalise(self.raw)
        keys = [(r.station_id, r.parameter, r.year) for r in records]
        assert keys == [("88045000", "DO", 2019), ("88045000", "DO", 2020), ("88027000", "DO", 2020)]

    def test_statistics_and_unit(self):
        by_key = {(r.station_id, r.year): r for r in self.collector.normalise(self.raw)}
        r2020 = by_key[("88045000", 2020)]
        assert (r2020.mean, r2020.min, r2020.max) == (8.758, 4.47, 10.53)
        assert r2020.unit == "mg/L"
        only_mean = by_key[("88045000", 2019)]
        assert only_mean.mean == 9.83 and only_mean.min is None and only_mean.max is None

    def test_alt_ids_location_and_source(self):
        combined = next(r for r in self.collector.normalise(self.raw) if r.station_id == "88027000")
        assert combined.alt_ids == ["GER69"]
        assert combined.location.latitude == -32.5 and combined.location.longitude == -53.3
        assert combined.source == DataSource.BRAZIL_ANA_RNQA
        assert isinstance(combined, WaterQualityAnnualSummary)

    def test_iqa_has_no_unit(self):
        raw = [{"parameter": "IQA", "attributes": _feature("88045000", MED_2021=71.2)["attributes"]}]
        (record,) = self.collector.normalise(raw)
        assert record.parameter == "IQA" and record.unit is None

    def test_missing_coordinates_give_no_location(self):
        raw = [{"parameter": "DO", "attributes": _feature("1", LATITUDE=None, MED_2020=5.0)["attributes"]}]
        (record,) = self.collector.normalise(raw)
        assert record.location is None

    def test_unknown_parameter_skipped(self):
        raw = [{"parameter": "pH", "attributes": _feature("1", MED_2020=7)["attributes"]}]
        assert self.collector.normalise(raw) == []

    def test_non_numeric_values_ignored(self):
        raw = [{"parameter": "DO", "attributes": _feature("1", MED_2020="n/a", MAX_2020="8,5")["attributes"]}]
        (record,) = self.collector.normalise(raw)
        assert record.mean is None and record.max == 8.5


class TestFetchRaw:
    def test_pages_with_result_offset_until_short_page(self):
        client = MagicMock()
        full = {"features": [_feature(str(i), MED_2020=1.0) for i in range(PAGE_SIZE)]}
        short = {"features": [_feature("last", MED_2020=1.0)]}
        client.get_json.side_effect = [full, short]
        rows = BrazilANARNQACollector(client=client).fetch_raw(parameters=["DO"])
        assert len(rows) == PAGE_SIZE + 1
        offsets = [c.kwargs["params"]["resultOffset"] for c in client.get_json.call_args_list]
        assert offsets == [0, PAGE_SIZE]
        assert client.get_json.call_args_list[0].args[0] == f"{FEATURE_SERVER}/2/query"

    def test_defaults_to_all_layers(self):
        client = MagicMock()
        client.get_json.return_value = {"features": []}
        BrazilANARNQACollector(client=client).fetch_raw()
        urls = [c.args[0] for c in client.get_json.call_args_list]
        assert urls == [f"{FEATURE_SERVER}/{layer}/query" for layer, _ in LAYERS.values()]

    def test_station_filter_is_escaped(self):
        client = MagicMock()
        client.get_json.return_value = {"features": []}
        BrazilANARNQACollector(client=client).fetch_raw(parameters=["DO"], station_ids=["88045000", "O'X"])
        assert client.get_json.call_args.kwargs["params"]["where"] == "CDESTACAO IN ('88045000','O''X')"

    def test_max_items_caps_per_layer(self):
        client = MagicMock()
        client.get_json.return_value = {"features": [_feature(str(i), MED_2020=1.0) for i in range(5)]}
        rows = BrazilANARNQACollector(client=client).fetch_raw(parameters=["DO"], max_items=3)
        assert len(rows) == 3

    def test_max_items_limits_the_requested_page_size(self):
        client = MagicMock()
        client.get_json.return_value = {"features": [_feature(str(i), MED_2020=1.0) for i in range(5)]}
        BrazilANARNQACollector(client=client).fetch_raw(parameters=["DO"], max_items=5)
        assert client.get_json.call_count == 1
        assert client.get_json.call_args.kwargs["params"]["resultRecordCount"] == 5

    def test_arcgis_error_body_raises(self):
        client = MagicMock()
        client.get_json.return_value = {"error": {"code": 404, "message": "Service not found"}}
        with pytest.raises(CollectorError):
            BrazilANARNQACollector(client=client).fetch_raw(parameters=["DO"])

    def test_unknown_parameter_rejected(self):
        with pytest.raises(ValueError):
            BrazilANARNQACollector(client=MagicMock()).fetch_raw(parameters=["pH"])


def test_collect_end_to_end():
    client = MagicMock()
    client.get_json.side_effect = [DO_PAGE]
    records = BrazilANARNQACollector(client=client).collect(parameters=["DO"])
    assert len(records) == 3
