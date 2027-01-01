"""Drift guards for the shared source registry (#163, #187).

The registry is the one place that describes every collector. These tests
make sure it cannot quietly fall out of step with the code: every collector
class must be registered, every registered key must build, the
``supports_station_lookup`` flag must match whether ``stations()`` is really
overridden, and license metadata must be present before a source can be
marked redistributable.
"""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest

from aquascope import collectors as collectors_pkg
from aquascope.collectors.base import BaseCollector
from aquascope.registry import (
    BUILTIN_SOURCE_KEYS,
    SOURCES,
    StationCatalog,
    build_collector,
    find_stations,
    redistributable_sources,
    source_keys,
    station_catalogs,
    station_sources,
)
from aquascope.schemas.station import VARIABLES, Station, in_bbox


def _collector_classes() -> dict[str, type[BaseCollector]]:
    return {
        name: obj
        for name, obj in inspect.getmembers(collectors_pkg, inspect.isclass)
        if issubclass(obj, BaseCollector) and obj is not BaseCollector
    }


@pytest.fixture(scope="module")
def built() -> dict[str, BaseCollector]:
    """Instantiate every registered source once (no network: constructors only)."""
    return {key: build_collector(key) for key in source_keys()}


def test_every_registered_key_builds(built):
    assert set(built) == set(SOURCES)
    for key, collector in built.items():
        assert isinstance(collector, BaseCollector), key


def test_every_collector_class_is_registered(built):
    """A collector class that no registry key builds is unreachable from CLI, dashboard, MCP and harvest."""
    registered_types = {type(c) for c in built.values()}
    unregistered = sorted(name for name, cls in _collector_classes().items() if cls not in registered_types)
    assert not unregistered, f"Collector classes missing from aquascope.registry: {unregistered}"


def test_station_lookup_flag_matches_override(built):
    for key, collector in built.items():
        assert SOURCES[key].supports_station_lookup == type(collector).supports_stations(), (
            f"{key}: registry says supports_station_lookup={SOURCES[key].supports_station_lookup} "
            f"but {type(collector).__name__}.stations() override is {type(collector).supports_stations()}"
        )


def test_default_stations_raises_not_implemented(built):
    for key, collector in built.items():
        if not SOURCES[key].supports_station_lookup:
            with pytest.raises(NotImplementedError):
                collector.stations()


@pytest.mark.parametrize("key", sorted(BUILTIN_SOURCE_KEYS))
def test_metadata_is_complete(key):
    meta = SOURCES[key]
    assert meta.key == key
    assert meta.label and meta.region and meta.description
    assert meta.agency, f"{key}: agency missing"
    assert meta.country, f"{key}: country missing"
    assert meta.variables, f"{key}: variables missing"
    assert set(meta.variables) <= set(VARIABLES)
    assert meta.output_model, f"{key}: output_model missing"
    assert meta.license, f"{key}: license missing"
    assert meta.attribution, f"{key}: attribution missing"
    if meta.redistributable:
        assert meta.license != "unknown", f"{key}: redistributable=True needs a real license id"
    if meta.requires_api_key:
        assert meta.api_key_signup_url, f"{key}: requires_api_key needs a signup URL"


def test_taiwan_wra_level_attribution_includes_ogdl_exhibit_notice():
    """#473: OGDL-Taiwan-1.0 Section 3.2 requires attribution in the form of the Exhibit."""
    attribution = SOURCES["taiwan_wra_level"].attribution
    assert "經濟部水利署" in attribution
    assert "2017" in attribution
    assert "即時水位資料" in attribution
    assert "Open Government Data License" in attribution
    assert "https://data.gov.tw/license" in attribution


def test_taiwan_wra_reservoir_attribution_includes_ogdl_exhibit_notice():
    """#473: OGDL-Taiwan-1.0 Section 3.2 requires attribution in the form of the Exhibit."""
    attribution = SOURCES["taiwan_wra_reservoir"].attribution
    assert "經濟部水利署" in attribution
    assert "2017" in attribution
    assert "水庫每日營運狀況" in attribution
    assert "Open Government Data License" in attribution
    assert "https://data.gov.tw/license" in attribution


def test_taiwan_wra_groundwater_attribution_includes_ogdl_exhibit_notice():
    """#473: OGDL-Taiwan-1.0 Section 3.2 requires attribution in the form of the Exhibit."""
    attribution = SOURCES["taiwan_wra_groundwater"].attribution
    assert "經濟部水利署" in attribution
    assert "2017" in attribution
    assert "地下水水位年度統計" in attribution
    assert "地下水水位觀測井井況" in attribution
    assert "Open Government Data License" in attribution
    assert "https://data.gov.tw/license" in attribution


def test_taiwan_wra_fhy_attribution_includes_ogdl_exhibit_notice():
    """#473: OGDL-Taiwan-1.0 Section 3.2 requires attribution in the form of the Exhibit."""
    attribution = SOURCES["taiwan_wra_fhy"].attribution
    assert "經濟部水利署" in attribution
    assert "2017" in attribution
    assert "防災資訊服務網" in attribution
    assert "Open Government Data License" in attribution
    assert "https://data.gov.tw/license" in attribution


def test_taiwan_wra_iot_records_the_portal_declaration_not_the_ogdl():
    """The IoT portal states its own 政府網站資料開放宣告, not the OGDL (#473).

    https://iot.wra.gov.tw/information.jsp (read 2026-11-16) grants free,
    non-exclusive, sub-licensable re-use and asks only that the source be
    stated ("然使用時，應註明出處"); neither that page nor the API guide names
    the Open Government Data License, so the registry records the declaration
    instead of claiming the OGDL.
    """
    source = SOURCES["taiwan_wra_iot"]
    assert source.license == "WRA-Open-Data-Declaration (free re-use with attribution)"
    assert source.redistributable
    assert "政府網站資料開放宣告" in source.attribution
    assert "https://iot.wra.gov.tw/information.jsp" in source.attribution


def test_poland_imgw_attribution_keeps_both_imgw_notices_verbatim():
    """#473: the terms require both notices word for word, source and processing side by side (§ 5 ust. 3 and 4)."""
    attribution = SOURCES["poland_imgw"].attribution
    assert (
        "Źródłem pochodzenia danych jest Instytut Meteorologii i Gospodarki Wodnej – Państwowy Instytut Badawczy"
        in attribution
    )
    assert (
        "Dane Instytutu Meteorologii i Gospodarki Wodnej – Państwowego Instytutu Badawczego zostały przetworzone"
        in attribution
    )


def test_helper_lists():
    assert set(station_sources()) == {k for k, m in SOURCES.items() if m.supports_station_lookup}
    assert set(station_sources("discharge")) <= set(station_sources())
    assert "usgs" in station_sources("discharge")
    assert "grdc" not in redistributable_sources()
    assert "usgs" in redistributable_sources()
    assert source_keys() == sorted(SOURCES)


def test_usgs_output_model():
    assert SOURCES["usgs"].output_model == "StreamflowReading | WaterLevelReading | WaterQualitySample"


def test_gemstat_open_archive_licence_and_attribution():
    meta = SOURCES["gemstat"]
    assert meta.license == "CC-BY-4.0"
    assert "gemstat" in redistributable_sources()
    assert "zenodo.13881899" in meta.attribution
    assert "national hydrological services" in meta.attribution


def test_wapor_licence_is_non_commercial_share_alike():
    """#473: FAO's WaPOR catalogue states CC BY-NC-SA 4.0 in the citation and in the resource constraints.

    The same record also shows a "License" badge that links to CC BY-SA 4.0(checked 2026-11-15), but the
    dataset's own required citation and ``resourceConstraints`` both name CC BY-NC-SA 4.0, so the stricter
    reading is recorded and the source is not mirrored.
    """
    meta = SOURCES["wapor"]
    assert meta.license == "CC-BY-NC-SA-4.0"
    assert meta.redistributable is False
    assert "CC BY-NC-SA 4.0" in meta.attribution
    assert "wapor" not in redistributable_sources()


def test_eu_wfd_records_the_eea_cc_by_terms():
    """#473: the EEA publishes its material under CC BY 4.0 and asks to be acknowledged as the source.

    The Agency's Legal notice (https://www.eea.europa.eu/en/legal-notice, modified 2026-07-02, read
    2026-11-15) states that EEA material "may be re-used without prior permission, free of charge, for
    commercial or non-commercial purposes, provided that the EEA is always acknowledged as the original
    source of the material" and that "Such acknowledgment must be included in each copy of the material".
    The Waterbase record itself says "License CC-BY 4.0 (...) Copyright holder: European Environment
    Agency (EEA)" with "No limitations to public access", so attribution is required and redistribution
    is not restricted.
    """
    meta = SOURCES["eu_wfd"]
    assert meta.license == "CC-BY-4.0"
    assert meta.redistributable is True
    assert "eu_wfd" in redistributable_sources()
    assert meta.attribution.startswith("© European Environment Agency (EEA)")
    assert "Waterbase" in meta.attribution and "CC BY 4.0" in meta.attribution


def test_greece_openhi_attribution_links_the_cc_by_sa_licence_and_notes_the_changes():
    """#473: OpenHi.net states CC BY-SA 4.0 and section 3(a)(1) also asks for the licence link.

    The bilingual licence page (https://openhi.net/licence/, page modified 2020-05-13, checked
    2026-11-16) says "The OpenHi.net data are provided under the Creative Commons
    Attribution-ShareAlike International 4.0 licence", and its Greek twin
    (https://openhi.net/licence-el/) says the same. Sharing an adapted copy therefore also needs
    a link to the licence and an indication of the changes, so the attribution names the network,
    links both the dataset and the licence, and records that AquaScope converts units and folds
    the 15-minute series to daily values in the Archive.
    """
    meta = SOURCES["greece_openhi"]
    assert meta.license == "CC-BY-SA-4.0"
    assert meta.redistributable is True
    assert "greece_openhi" in redistributable_sources()
    assert "OpenHi.net" in meta.attribution
    assert "ITIA" in meta.attribution and "NTUA" in meta.attribution
    assert "https://openhi.net/" in meta.attribution
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in meta.attribution
    assert "modified by AquaScope" in meta.attribution


def test_copernicus_points_at_the_early_warning_data_store():
    meta = SOURCES["copernicus"]
    assert meta.label == "Copernicus EWDS"
    assert "EWDS" in meta.description and "ERA5" not in meta.description
    assert meta.homepage == "https://ewds.climate.copernicus.eu/"
    assert meta.api_key_signup_url == "https://ewds.climate.copernicus.eu/how-to-api"
    assert meta.license == "CEMS-FLOODS-licence"


def test_korea_wamis_records_the_hrfco_open_api_terms():
    """korea_wamis is mirrored under the operating agency's terms, so both the id and the credit must stay.

    The licence comes from the Han River Flood Control Office (HRFCO), which runs WAMIS: article 10 of its
    Open API terms permits free re-use "저작자 및 출처 표시 조건으로" (with the author and the source named),
    and data.go.kr lists the same WAMIS dataset as 이용허락범위 제한 없음 (no restriction on use).
    """
    meta = SOURCES["korea_wamis"]
    assert meta.agency == "Han River Flood Control Office, Ministry of Climate, Energy and Environment"
    assert meta.license != "unknown"
    assert meta.license == "HRFCO Open API Terms (free use with attribution)"
    assert meta.redistributable is True
    assert "한강홍수통제소" in meta.attribution, "the operating agency must be named"
    assert "기후에너지환경부" in meta.attribution
    assert "wamis.go.kr" in meta.attribution, "the source site must be named"


def test_station_variables_validated():
    with pytest.raises(ValueError):
        Station(source="x", station_id="1", latitude=0, longitude=0, variables=("lava",))


def test_in_bbox():
    assert in_bbox(10, 20, None)
    assert in_bbox(10, 20, (19, 9, 21, 11))
    assert not in_bbox(10, 25, (19, 9, 21, 11))


class _Good(BaseCollector):
    name = "good"

    def __init__(self):
        pass

    def fetch_raw(self, **kwargs):
        return []

    def normalise(self, raw):
        return []

    def stations(self, *, bbox=None, variable=None, max_items=None):
        pts = [Station(source="good", station_id="a", latitude=1.0, longitude=2.0, variables=("discharge",))]
        return [p for p in pts if in_bbox(p.latitude, p.longitude, bbox)]


class _Bad(_Good):
    name = "bad"

    def stations(self, *, bbox=None, variable=None, max_items=None):
        raise RuntimeError("endpoint 404")


def test_station_catalogs_keeps_failures_visible():
    def fake_build(key, api_key=None, **kw):
        return _Good() if key == "usgs" else _Bad()

    with patch("aquascope.registry.build_collector", side_effect=fake_build):
        cats = station_catalogs(sources=["usgs", "uk_ea"])
    assert set(cats) == {"usgs", "uk_ea"}
    assert isinstance(cats["usgs"], StationCatalog)
    assert cats["usgs"].ok and len(cats["usgs"].stations) == 1
    assert not cats["uk_ea"].ok and "endpoint 404" in cats["uk_ea"].error
    with patch("aquascope.registry.build_collector", side_effect=fake_build):
        flat = find_stations(sources=["usgs", "uk_ea"])
        empty = find_stations(sources=["usgs"], bbox=(100, 40, 101, 41))
    assert [s.station_id for s in flat] == ["a"]
    assert empty == []


def test_colorado_cdss_carries_the_state_disclaimer():
    """The DWR terms ask downstream sites to reproduce the disclaimer verbatim (#473)."""
    meta = SOURCES["colorado_cdss"]
    assert meta.license == "unknown"
    assert meta.redistributable is False
    required = (
        "The data made available here has been modified for use from its original source, "
        "which is the State of Colorado.",
        "THE STATE OF COLORADO MAKES NO REPRESENTATIONS OR WARRANTY AS TO THE COMPLETENESS, "
        "ACCURACY, TIMELINESS, OR CONTENT OF ANY DATA MADE AVAILABLE THROUGH THIS SITE.",
        "THE STATE OF COLORADO EXPRESSLY DISCLAIMS ALL WARRANTIES, WHETHER EXPRESS OR IMPLIED, "
        "INCLUDING ANY IMPLIED WARRANTIES OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.",
        "The data is subject to change as modifications and updates are complete.",
        "It is understood that the information contained in the Web feed is being used at one's "
        "own risk.",
    )
    for sentence in required:
        assert sentence in meta.attribution


def test_a_wrapped_catalog_failure_keeps_its_cause():
    """BOM wraps every failed parameter type in one RuntimeError; the 503 under it must reach the health report
    (#498), or the harvest files the outage as an unclassified code fault."""

    class _Wrapped:
        def stations(self, **kw):
            try:
                raise RuntimeError("All 3 attempts failed for https://www.bom.gov.au/waterdata/services (status 503)")
            except RuntimeError as exc:
                raise RuntimeError("BOM getStationList failed for all 10 parameter type(s)") from exc

    with patch("aquascope.registry.build_collector", return_value=_Wrapped()):
        cat = station_catalogs(sources=["bom"])["bom"]
    assert cat.error.startswith("RuntimeError: BOM getStationList failed for all 10")
    assert "(from RuntimeError: All 3 attempts failed" in cat.error and "status 503" in cat.error


def test_station_catalogs_rejects_unknown_source():
    with pytest.raises(ValueError):
        station_catalogs(sources=["nope"])


def test_station_catalogs_filters_by_variable():
    """Sources that don't measure the variable are skipped without being called."""
    with patch("aquascope.registry.build_collector") as fake:
        cats = station_catalogs(sources=["ireland_opw"], variable="discharge")
    assert cats == {}
    fake.assert_not_called()


def _plain_http_hosts(collector: BaseCollector) -> list[str]:
    """Module-level and class-level ``http://`` URLs a collector calls (station page links inside functions are not)."""
    import sys

    module = sys.modules[type(collector).__module__]
    found: list[str] = []
    for name, value in list(vars(module).items()) + list(vars(type(collector)).items()):
        if name.startswith("__"):
            continue
        values = value.values() if isinstance(value, dict) else [value]
        found.extend(v for v in values if isinstance(v, str) and v.startswith("http://"))
    return found


def test_plain_http_catalog_sources_are_declared_browser_unreachable(built):
    """A plain-http API cannot be called from the https Explorer (mixed content), so its pins must say so (#408).

    Hydroscope shipped 704 clickable pins whose every click failed silently.
    This refuses the next one: a catalogue source whose collector talks to an
    ``http://`` host has to carry ``browser_reachable=False`` so the station
    card explains itself instead of reporting an empty record.
    """
    undeclared = {
        key for key in station_sources()
        if _plain_http_hosts(built[key]) and SOURCES[key].browser_reachable
    }
    assert not undeclared, f"http-only catalogue sources not declared browser_reachable=False: {sorted(undeclared)}"
    # The check is not vacuous: it sees the known case.
    assert _plain_http_hosts(built["greece_hydroscope"]) and not SOURCES["greece_hydroscope"].browser_reachable


def test_browser_reachable_defaults_on():
    unreachable = sorted(k for k, m in SOURCES.items() if not m.browser_reachable)
    assert unreachable == [
        "bom", "ghana_gmet", "greece_hydroscope", "greece_openhi", "japan_mlit", "poland_imgw",
    ], unreachable

@pytest.mark.parametrize(
    "source_id",
    ["taiwan_datagov", "taiwan_civil_iot", "taiwan_cwa", "taiwan_moenv"],
)
def test_taiwan_sources_carry_the_ogdl_exhibit_notice(source_id):
    """The OGDL asks for the Exhibit notice, not just the licence name (#473).

    The English licence text at https://data.gov.tw/license (read 2026-11-16)
    says in section 3.2 that a user "must make an explicit notice of statement
    as attribution requested in the Exhibit", and that failing to comply voids
    the granted rights ab initio. The Exhibit asks for the provider, the
    dataset, the sentence below and the licence URL, so every Taiwanese source
    in the registry carries the sentence and the link.
    """
    source = SOURCES[source_id]
    assert source.license == "OGDL-Taiwan-1.0"
    assert source.redistributable
    assert "政府資料開放授權條款 (Open Government Data License)" in source.attribution
    assert "使用者於遵守本條款各項規定之前提下，得利用之" in source.attribution
    assert "https://data.gov.tw/license" in source.attribution


@pytest.mark.parametrize(
    ("source_id", "notice"),
    [
        (
            "taiwan_datagov",
            "經濟部水利署 (Water Resources Agency, MOEA) 2017 [即時水位資料]；"
            "經濟部水利署 2023 [即時地下水水位資料]",
        ),
        (
            "taiwan_moenv",
            "環境部 (Ministry of Environment) 2013 [河川水質監測資料]",
        ),
    ],
)
def test_taiwan_sources_name_the_dataset_and_release_year(source_id, notice):
    """The Exhibit names each data.gov.tw dataset and its release year (#473).

    The years come from the `上架日期` column of the data.gov.tw dataset export
    (read 2026-11-16): 25768 即時水位資料 2017-09-12, 161082 即時地下水水位資料
    2023-02-23 and 6078 河川水質監測資料 2013-05-22.
    """
    assert notice in SOURCES[source_id].attribution


def test_taiwan_cwa_cites_codis_and_its_declaration():
    """The collector uses CODiS, whose footer links to CWA's declaration."""
    attribution = SOURCES["taiwan_cwa"].attribution
    assert "交通部中央氣象署 CODiS 氣候觀測資料查詢服務" in attribution
    assert "https://www.cwa.gov.tw/V8/C/information.html" in attribution
    assert "氣象觀測站-全測站逐時氣象資料" not in attribution
