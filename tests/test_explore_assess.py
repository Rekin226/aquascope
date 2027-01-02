"""``assess_site`` (#306): the data reconnaissance behind "what can be answered here".

The catalog is in memory and BasinATLAS and the similarity search are
replaced by fakes; what is checked is the contract the CLI, the MCP tool, the
Analyst and the Explorer card all read (docs/solve-design.md).
"""

from __future__ import annotations

import gzip
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from aquascope import explore
from aquascope.archive import catalog
from aquascope.methods import DEFENSIBLE, MARGINAL, NOT_DEFENSIBLE, method_ids


def _row(source, sid, name, lat, lon, variables, start, end=None, river=None):
    return {"source": source, "station_id": sid, "name": name, "latitude": lat, "longitude": lon,
            "variables": list(variables), "period_start": start, "period_end": end, "url": None, "river": river,
            "country": None, "agency": None, "license": None, "redistributable": True, "extra": {}}


KINGSTON = _row("uk_ea", "8496ce69", "Kingston", 51.4150, -0.3080, ["discharge", "water_level"], "1883-01-01",
                river="River Thames")
RAIN = _row("uk_ea", "rain1", "Teddington rain", 51.43, -0.33, ["precipitation"], "1990-01-01", "2015-06-30")
SEINE_SHORT = _row("hubeau_hydrometrie", "F1", "La Seine à Paris", 48.85, 2.35, ["discharge"], "2019-01-01",
                   "2024-01-01", river="La Seine")
MARNE_12 = _row("hubeau_hydrometrie", "F2", "La Marne à Gournay", 48.86, 2.58, ["discharge"], "2012-01-01",
                "2024-01-01", river="La Marne")
STUB = _row("usgs", "USGS-9", "Stub Creek", 40.0, -105.0, ["discharge"], "2023-01-01", "2023-05-31")
CATALOG = [KINGSTON, RAIN, SEINE_SHORT, MARNE_12, STUB]

CATCHMENT = {
    "sub_basin": {"hybas_id": 2120001, "up_area": 9948.0},
    "upstream": {"n_sub_basins": 400, "note": "n"},
    "attributes": {"area_km2": 9900.0, "upstream_area_km2": 9948.0, "elevation_m": {"value": 110.0},
                   "aridity_index": {"value": 1.2}, "degree_of_regulation_pct": {"value": 3.0}},
}
DONORS = {"k": 10, "n_candidates": 3000, "stations": [{"source": "x", "station_id": str(i)} for i in range(10)]}


@pytest.fixture
def small_catalog():
    catalog.set_catalog(CATALOG)
    try:
        yield CATALOG
    finally:
        catalog.set_catalog(None)


@pytest.fixture
def archive():
    with patch("aquascope.mcp_server.describe_catchment", return_value=CATCHMENT) as desc, \
         patch("aquascope.mcp_server.similar_basins", return_value=DONORS) as sim:
        yield desc, sim


def _row_for(res, method):
    return next(r for r in res["sufficiency"] if r["method"] == method)


def test_gauged_site_with_a_long_record_supports_at_site_flood_frequency(small_catalog, archive):
    res = explore.assess_site(51.415, -0.308, problem="flood_risk", return_period=100)
    json.dumps(res)  # the contract is plain JSON
    assert set(res) == {"point", "stations", "catchment", "context", "sufficiency", "notes"}
    assert res["point"] == {"lat": 51.415, "lon": -0.308}
    # nearest first, true catalog spans
    assert [s["station_id"] for s in res["stations"]] == ["8496ce69", "rain1"]
    assert res["stations"][0]["distance_km"] == 0.0 and res["stations"][0]["years"] > 140
    assert res["stations"][0]["period_start"] == "1883-01-01"
    ctx = res["context"]
    assert not ctx["ungauged"] and ctx["years_by_variable"]["discharge"] > 140
    assert ctx["resolution_by_variable"] == {"discharge": "daily", "water_level": "daily", "precipitation": "daily"}
    assert ctx["area_km2"] == 9948.0 and ctx["donors"] == 10 and ctx["return_period"] == 100.0
    assert set(ctx["available"]) == {"forcing", "gcms>=3", "glofas", "temperature"}
    assert res["catchment"]["upstream_area_km2"] == 9948.0 and res["catchment"]["dams"] == 3.0
    ffa = _row_for(res, "at_site_flood_frequency")
    assert ffa["status"] == DEFENSIBLE and ffa["station"] == {"source": "uk_ea", "station_id": "8496ce69"}
    assert ffa["tool"] == "analyze_station" and ffa["label"]
    # defensible first
    order = [r["status"] for r in res["sufficiency"]]
    assert order == sorted(order, key=[DEFENSIBLE, MARGINAL, NOT_DEFENSIBLE].index)
    # the default fetch serves the full record now (#270), so no note claims a 40-year cap
    assert not any("last 40 years" in n for n in res["notes"])
    assert any("daily is assumed" in n for n in res["notes"])
    assert any("ends in 2015" in n for n in res["notes"])  # the rain gauge stopped reporting


def test_the_station_a_span_came_from_is_listed_even_at_a_dense_site(archive):
    """At a dense site the well that gives the groundwater years can be beyond the nearest 25; the playbook
    that reads the context and then asks for the station must find it in the list."""
    from aquascope import playbooks as pbk

    dense = [_row("uk_ea", f"g{i}", f"Gauge {i}", 53.0 + 0.001 * i, -2.0, ["discharge"], "1990-01-01")
             for i in range(30)]
    well = _row("uk_ea", "well", "The well", 53.04, -2.0, ["groundwater_level"], "1995-01-01")
    catalog.set_catalog(dense + [well])
    try:
        res = explore.assess_site(53.0, -2.0)
    finally:
        catalog.set_catalog(None)
    assert res["context"]["years_by_variable"]["groundwater_level"] > 30
    assert len(res["stations"]) == explore._MAX_STATIONS_LISTED + 1
    assert res["stations"][-1]["station_id"] == "well", "beyond the nearest 25, listed all the same"
    study = pbk.plan("groundwater_decline", res)
    assert study.plan["branch"] == "well" and study.plan["station"]["station_id"] == "well"


def test_problem_filters_the_table_and_unknown_problem_raises(small_catalog, archive):
    res = explore.assess_site(51.415, -0.308, problem="flood_risk")
    assert {r["method"] for r in res["sufficiency"]} == set(method_ids("flood_risk"))
    with pytest.raises(ValueError, match="unknown problem"):
        explore.assess_site(51.415, -0.308, problem="lava")


def test_gauged_site_with_a_short_record_is_not_defensible_for_flood_frequency(small_catalog, archive):
    res = explore.assess_site(48.85, 2.35, radius_km=10, return_period=100)
    assert res["context"]["years_by_variable"] == {"discharge": 5.0}
    ffa = _row_for(res, "at_site_flood_frequency")
    assert ffa["status"] == NOT_DEFENSIBLE and "below the 10-year floor" in ffa["reason"]
    assert ffa["station"] == {"source": "hubeau_hydrometrie", "station_id": "F1"}
    assert _row_for(res, "flow_duration")["status"] == DEFENSIBLE  # five years is enough for an FDC
    assert _row_for(res, "trend_mann_kendall")["status"] == NOT_DEFENSIBLE


def test_return_period_far_beyond_the_record_is_marginal(small_catalog, archive):
    res = explore.assess_site(48.86, 2.58, radius_km=10, problem="flood_risk", return_period=100)
    ffa = _row_for(res, "at_site_flood_frequency")
    assert ffa["status"] == MARGINAL and "T = 100" in ffa["reason"]
    assert ffa["station"]["station_id"] == "F2"


def test_ungauged_site_points_at_the_regionalisation_path(small_catalog, archive):
    res = explore.assess_site(-20.0, 130.0)
    assert res["stations"] == [] and res["context"]["ungauged"] is True
    assert res["context"]["years_by_variable"] == {}
    for method in ("at_site_flood_frequency", "flow_duration", "spi", "sgi", "gr4j_calibration", "trend_mann_kendall"):
        row = _row_for(res, method)
        assert row["status"] == NOT_DEFENSIBLE and row["station"] is None, method
    for method in ("similar_basins", "regionalize_signatures", "glofas_cross_check"):
        assert _row_for(res, method)["status"] == DEFENSIBLE, method
    assert any("regionalisation path" in n for n in res["notes"])
    assert any(n.startswith("No catalog gauge within 50 km") for n in res["notes"])
    # a point with nothing in range does not get one "too far" note per variable
    assert not any("beyond the 50 km radius" in n for n in res["notes"])


def test_nearest_gauge_beyond_the_radius_is_noted(small_catalog, archive):
    res = explore.assess_site(48.85, 2.35, radius_km=10, problem="drought")
    assert _row_for(res, "spi")["status"] == NOT_DEFENSIBLE
    too_far = [n for n in res["notes"] if "Nearest precipitation gauge" in n]
    assert len(too_far) == 1 and "Teddington rain" in too_far[0] and "beyond the 10 km radius" in too_far[0]


def test_suspiciously_short_catalog_span_is_flagged(small_catalog, archive):
    res = explore.assess_site(40.0, -105.0, radius_km=5)
    assert res["context"]["years_by_variable"]["discharge"] < 1
    assert any("suspiciously short" in n for n in res["notes"])


def test_catchment_failure_is_a_note_not_an_error(small_catalog):
    with patch("aquascope.mcp_server.describe_catchment", return_value={"error": "basins files unreachable"}), \
         patch("aquascope.mcp_server.similar_basins", return_value={"error": "no catchment"}):
        res = explore.assess_site(51.415, -0.308, problem="ungauged_flow")
    assert res["catchment"] == {"error": "basins files unreachable"}
    assert res["context"]["area_km2"] is None and res["context"]["donors"] is None
    assert any("Catchment not described" in n for n in res["notes"])
    assert any("Donor search not available" in n for n in res["notes"])
    assert _row_for(res, "regionalize_signatures")["status"] == NOT_DEFENSIBLE


def test_a_lumped_model_is_refused_above_its_area_ceiling(small_catalog):
    big = {**CATCHMENT, "attributes": {"area_km2": 101033.0, "upstream_area_km2": 101033.0}}
    with patch("aquascope.mcp_server.describe_catchment", return_value=big), \
         patch("aquascope.mcp_server.similar_basins", return_value=DONORS):
        res = explore.assess_site(51.415, -0.308, problem="climate_change")
    gr4j = _row_for(res, "gr4j_calibration")
    assert gr4j["status"] == NOT_DEFENSIBLE and "ceiling" in gr4j["reason"]


def test_caller_hints_skip_the_archive_lookups(small_catalog, archive):
    desc, sim = archive
    res = explore.assess_site(51.415, -0.308, area_km2=250.0, donors=4)
    assert not desc.called and not sim.called
    assert res["catchment"] == {"area_km2": 250.0, "upstream_area_km2": 250.0, "source": "caller"}
    assert res["context"]["area_km2"] == 250.0 and res["context"]["donors"] == 4
    assert any("supplied by the caller" in n for n in res["notes"])


# ── a gauge the catalog has no span for (the probe) ─────────────────────────

NO_SPAN = _row("usgs", "USGS-7", "Unspanned Creek", 45.0, -100.0, ["discharge"], None)
NO_SPAN_DWS = _row("south_africa_dws", "A2H012", "Crocodile River at Kalkheuwel", -25.82, 27.92, ["discharge"],
                   None)


def test_without_the_probe_a_gauge_with_no_catalog_span_is_not_counted(archive):
    catalog.set_catalog([NO_SPAN])
    try:
        with patch.object(explore, "fetch_series") as fetch:
            res = explore.assess_site(45.0, -100.0, problem="flood_risk")
        fetch.assert_not_called()
    finally:
        catalog.set_catalog(None)
    assert res["context"]["ungauged"]
    assert any("no record span" in n for n in res["notes"])


def test_the_probe_fetches_the_record_and_counts_the_gauge(archive):
    import pandas as pd

    idx = pd.date_range("1990-01-01", "2019-12-31", freq="D")
    got = {"series": pd.Series(1.0, index=idx), "variable": "discharge", "unit": "m3/s", "note": ""}
    catalog.set_catalog([NO_SPAN])
    try:
        with patch.object(explore, "fetch_series", return_value=got) as fetch:
            res = explore.assess_site(45.0, -100.0, problem="flood_risk", probe_km=10.0)
        fetch.assert_called_once()
    finally:
        catalog.set_catalog(None)
    st = res["stations"][0]
    assert st["years"] == 30.0 and st["span_source"] == "probed" and st["period_start"] == "1990-01-01"
    assert not res["context"]["ungauged"] and res["context"]["years_by_variable"]["discharge"] == 30.0
    assert any("its record was fetched" in n for n in res["notes"])
    assert not any("not counted" in n for n in res["notes"])


def test_a_source_aquascope_cannot_fetch_is_said_plainly(archive):
    catalog.set_catalog([NO_SPAN_DWS])
    try:
        with patch.object(explore, "fetch_series") as fetch:
            res = explore.assess_site(-25.82, 27.92, problem="flood_risk", probe_km=10.0)
        fetch.assert_not_called()
    finally:
        catalog.set_catalog(None)
    note = next(n for n in res["notes"] if "Kalkheuwel" in n)
    assert "cannot fetch south_africa_dws records yet" in note and "attached as a table" in note
    assert sum("Kalkheuwel" in n for n in res["notes"]) == 1


# ── the quality half (#375) ─────────────────────────────────────────────────

def _daily_record(start="1960-01-01", end="2019-12-31", level=100.0):
    index = pd.date_range(start, end, freq="D")
    return pd.Series(level + 10.0 * np.sin(2 * np.pi * index.dayofyear / 365.25), index=index)


def test_record_quality_half_sees_completeness_and_the_long_gap():
    whole = _daily_record()
    gappy = whole.drop(whole.loc["1971-01-01":"1984-12-31"].index)
    complete = explore.record_quality_half(whole, "discharge")
    hole = explore.record_quality_half(gappy, "discharge")
    assert complete["completeness"] == 1.0
    assert hole["completeness"] < complete["completeness"]
    assert hole["completeness"] < 0.8
    assert complete["longest_gap_days"] == 0  # a daily record with no missing day: nothing missing
    assert hole["longest_gap_days"] > complete["longest_gap_days"]
    assert hole["longest_gap_days"] > 14 * 365
    assert json.loads(json.dumps(hole)) == hole


def test_a_single_observation_has_no_gap():
    """No step exists, so the gap is 0 rather than -1 (the step minus one)."""
    half = explore.record_quality_half(pd.Series([100.0], index=pd.DatetimeIndex(["2000-01-01"])), "discharge")
    assert half["longest_gap_days"] == 0


def test_quality_flags_follow_the_first_finite_reading_at_each_timestamp():
    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-01", "2024-01-02"])
    values = pd.Series([np.inf, 0.0, 7.0, 8.0], index=dates)
    flags = pd.Series(["suspect", "approved", "provisional", "suspect"], index=dates)
    half = explore.record_quality_half(values, "discharge", quality=flags)
    assert half["flagged_fraction"] == 0.5
    assert half["completeness"] == 1.0


def test_record_with_no_finite_values_has_the_empty_quality_result():
    dates = pd.date_range("2024-01-01", periods=3)
    half = explore.record_quality_half(pd.Series([-np.inf, np.nan, np.inf], index=dates), "discharge",
                                       quality=pd.Series("suspect", index=dates))
    assert half == {"completeness": 0.0, "longest_gap_days": 0, "flagged_fraction": 0.0, "change_points": []}


def test_record_quality_groups_observations_by_calendar_day():
    index = pd.date_range("2024-01-01 09:00", periods=3, freq="D", tz="Europe/Warsaw")
    values = pd.Series([1.0, 2.0, 3.0], index=index)
    complete = explore.record_quality_half(values, "discharge")
    assert complete["completeness"] == 1.0
    assert complete["longest_gap_days"] == 0

    hourly_index = pd.date_range("2024-01-01", periods=72, freq="h")
    hourly = pd.Series(1.0, index=hourly_index)
    flags = pd.Series("approved", index=hourly_index)
    flags.iloc[0] = "suspect"
    complete = explore.record_quality_half(hourly, "discharge", quality=flags)
    assert complete["completeness"] == 1.0
    assert complete["longest_gap_days"] == 0
    assert complete["flagged_fraction"] == round(1 / 72, 4)
    gappy = explore.record_quality_half(hourly[hourly.index.day != 2], "discharge")
    assert gappy["completeness"] == 0.667  # assess_quality rounds the percentage to one decimal
    assert gappy["longest_gap_days"] == 1


def test_the_longest_gap_is_the_long_one_after_three_short_ones():
    """#375 review: three short outages sit before a 14-year hole in date order, and the report said 7 days.
    The longest gap is the days the longest outage misses, taken from the index itself."""
    whole = _daily_record()
    gappy = whole.drop(whole.loc["1971-01-01":"1984-12-31"].index)
    for start in ("1960-03-01", "1963-07-01", "1967-02-01"):
        gappy = gappy.drop(pd.date_range(start, periods=6))
    half = explore.record_quality_half(gappy, "discharge")
    # A 6-day outage misses 6 days, and the three of them come before the hole, which misses 5,114.
    assert half["longest_gap_days"] == (pd.Timestamp("1985-01-01") - pd.Timestamp("1970-12-31")).days - 1
    assert half["longest_gap_days"] == 5114
    assert half["longest_gap_days"] > 14 * 365


def test_record_quality_half_reports_the_pettitt_shift_and_flags():
    index = pd.date_range("1960-01-01", "2019-12-31", freq="D")
    values = np.where(index.year < 1991, 100.0, 50.0) + 5.0 * np.sin(2 * np.pi * index.dayofyear / 365.25)
    quality = pd.Series("approved", index=index)
    quality.iloc[:200] = "provisional"
    quality.iloc[200:250] = "suspect"
    half = explore.record_quality_half(pd.Series(values, index=index), "discharge", quality=quality)
    assert half["change_points"] == [1991]
    assert half["flagged_fraction"] == round(250 / len(index), 4)


def test_a_partial_year_does_not_make_a_change_point():
    """#375 review: the mean of a partial year is the mean of part of a season, so Pettitt on those means can
    report a shift in the record's coverage. A record whose first 20 years carry only their winters has no
    step in it, and a year now counts only when 330 of its days have a value, as paint's complete years do."""
    index = pd.date_range("1960-01-01", "2019-12-31", freq="D")
    seasonal = pd.Series(100.0 + 50.0 * np.sin(2 * np.pi * index.dayofyear / 365.25), index=index)
    winter = index.month.isin([12, 1, 2])
    partial = seasonal[(index.year >= 1980) | winter]

    from aquascope.analysis.changepoint import pettitt_test

    # What the review is about: the calendar years' means as they stand flag a shift at the coverage change.
    naive = pettitt_test(partial.resample("YS").mean().dropna())
    assert naive is not None and naive.timestamp is not None

    half = explore.record_quality_half(partial, "discharge")
    assert half["completeness"] < 0.8
    assert half["change_points"] == []


def _write_mirror(root, series, quality=None):
    from aquascope.archive.observations import obs_path, series_to_csv_gz

    path = obs_path(root, "discharge", "uk_ea", "8496ce69")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(series_to_csv_gz(series, quality=quality))
    return path


def test_assess_site_fills_the_quality_half_from_a_local_mirror(small_catalog, archive, tmp_path, monkeypatch):
    index = pd.date_range("1960-01-01", "2019-12-31", freq="D")
    series = pd.Series(np.where(index.year < 1991, 100.0, 50.0)
                       + 5.0 * np.sin(2 * np.pi * index.dayofyear / 365.25), index=index)
    quality = pd.Series("approved", index=index)
    quality.iloc[:100] = "provisional"
    _write_mirror(tmp_path, series, quality=quality)
    monkeypatch.setenv(explore.ARCHIVE_MIRROR_ENV, str(tmp_path))

    res = explore.assess_site(51.415, -0.308, problem="flood_risk")
    ctx = res["context"]
    assert ctx["completeness_by_variable"] == {"discharge": 1.0}
    assert ctx["longest_gap_days"] == {"discharge": 0}
    assert ctx["flagged_fraction"]["discharge"] == round(100 / len(index), 4)
    assert ctx["change_points"] == {"discharge": [1991]}
    ffa = _row_for(res, "at_site_flood_frequency")
    assert ffa["status"] == MARGINAL and "1991" in ffa["reason"]
    assert any("change point in 1991" in n for n in res["notes"])


def test_assess_site_demotes_a_long_record_with_a_14_year_hole(small_catalog, archive, tmp_path, monkeypatch):
    """#375: a 60-year span with a 14-year hole is no longer judged on length alone."""
    whole = _daily_record()
    gappy = whole.drop(whole.loc["1971-01-01":"1984-12-31"].index)
    _write_mirror(tmp_path, gappy)
    monkeypatch.setenv(explore.ARCHIVE_MIRROR_ENV, str(tmp_path))

    res = explore.assess_site(51.415, -0.308, problem="flood_risk")
    ctx = res["context"]
    assert ctx["completeness_by_variable"]["discharge"] < 0.8
    assert ctx["longest_gap_days"]["discharge"] > 14 * 365
    ffa = _row_for(res, "at_site_flood_frequency")
    assert ffa["status"] == MARGINAL
    assert "carry a value" in ffa["reason"] and "gap" in ffa["reason"]


def test_assess_site_without_a_mirror_keeps_the_quality_half_empty(small_catalog, archive, monkeypatch):
    monkeypatch.delenv(explore.ARCHIVE_MIRROR_ENV, raising=False)
    with patch("aquascope.archive.observations.fetch_archived_series") as fetch:
        res = explore.assess_site(51.415, -0.308)
    fetch.assert_not_called()
    ctx = res["context"]
    assert ctx["completeness_by_variable"] == {}
    assert ctx["longest_gap_days"] == {}
    assert ctx["flagged_fraction"] == {}
    assert ctx["change_points"] == {}
    assert res["sufficiency"] and json.loads(json.dumps(res))
    assert any("no local Archive mirror is configured" in n for n in res["notes"])


def test_a_mirror_without_the_station_or_a_corrupt_file_is_a_note(small_catalog, archive, tmp_path, monkeypatch):
    monkeypatch.setenv(explore.ARCHIVE_MIRROR_ENV, str(tmp_path))
    res = explore.assess_site(51.415, -0.308)
    assert res["context"]["completeness_by_variable"] == {}
    assert any("holds no usable file" in n for n in res["notes"])

    path = _write_mirror(tmp_path, _daily_record())
    path.write_bytes(b"not a gzip file")
    res = explore.assess_site(51.415, -0.308)
    assert res["context"]["completeness_by_variable"] == {}
    assert any("holds no usable file" in n for n in res["notes"])
    assert json.loads(json.dumps(res))


# ── the opt-in read from the Archive on Hugging Face (#375 follow-up) ───────


class _HubResponse:
    """What ``urllib.request.urlopen`` hands back for a file the Hub has."""

    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _hub_file(series, quality=None) -> bytes:
    from aquascope.archive.observations import series_to_csv_gz

    return series_to_csv_gz(series, quality=quality)


def _not_found(url):
    import urllib.error

    return urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def _hub_has_nothing(url, timeout=None):
    raise _not_found(url)


@pytest.mark.parametrize("hub", [False, True], ids=["local-mirror", "hosted-archive"])
def test_only_finite_archived_readings_count_toward_record_quality(small_catalog, archive, tmp_path, monkeypatch, hub):
    from aquascope.archive.observations import obs_path

    data = gzip.compress(b"date,value,quality\n2024-01-01,0,approved\n2024-01-02,inf,suspect\n"
                         b"2024-01-03,-inf,provisional\n2024-01-05,21,approved\n"
                         b"2024-01-06,24,approved\n2024-01-07,25,approved\n")
    if hub:
        def urlopen(url, timeout=None):
            if url == explore._hub_url("uk_ea", "8496ce69", "discharge"):
                return _HubResponse(data)
            raise _not_found(url)

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
    else:
        path = obs_path(tmp_path, "discharge", "uk_ea", "8496ce69")
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        monkeypatch.setenv(explore.ARCHIVE_MIRROR_ENV, str(tmp_path))
    ctx = explore.assess_site(51.415, -0.308, archive_hub=hub)["context"]
    assert ctx["completeness_by_variable"]["discharge"] == 0.571
    assert ctx["longest_gap_days"]["discharge"] == 3
    assert ctx["flagged_fraction"]["discharge"] == 0.0


def test_the_hub_url_is_the_archive_layout_on_the_dataset():
    url = explore._hub_url("uk_ea", "8496ce69", "discharge")
    assert url == ("https://huggingface.co/datasets/Rekin226/aquascope-gauges/resolve/main/"
                   "obs/discharge/uk_ea/8496ce69.csv.gz")
    assert explore._hub_url("usgs", "a/b", "discharge").endswith("obs/discharge/usgs/a_b.csv.gz")


def test_the_hub_read_is_off_by_default(small_catalog, archive):
    with patch("urllib.request.urlopen") as urlopen:
        res = explore.assess_site(51.415, -0.308)
    urlopen.assert_not_called()  # opt-in: the default reconnaissance stays offline
    assert res["context"]["completeness_by_variable"] == {}
    note = next(n for n in res["notes"] if n.startswith("Record quality was not assessed"))
    assert "set AQUASCOPE_ARCHIVE_HUB=1 to turn it on" in note


@pytest.mark.parametrize("opt_in", ["argument", "env"])
def test_a_hub_hit_fills_the_quality_half(small_catalog, archive, monkeypatch, opt_in):
    index = pd.date_range("1960-01-01", "2019-12-31", freq="D")
    series = pd.Series(np.where(index.year < 1991, 100.0, 50.0)
                       + 5.0 * np.sin(2 * np.pi * index.day_of_year / 365.25), index=index)
    quality = pd.Series("approved", index=index)
    quality.iloc[:100] = "suspect"
    asked: list[str] = []

    def urlopen(url, timeout=None):
        asked.append(url)
        if url == explore._hub_url("uk_ea", "8496ce69", "discharge"):
            return _HubResponse(_hub_file(series, quality))
        raise _not_found(url)

    kwargs = {"archive_hub": True} if opt_in == "argument" else {}
    if opt_in == "env":
        monkeypatch.setenv(explore.ARCHIVE_HUB_ENV, "1")
    with patch("urllib.request.urlopen", side_effect=urlopen):
        res = explore.assess_site(51.415, -0.308, problem="flood_risk", **kwargs)
    assert explore._hub_url("uk_ea", "8496ce69", "discharge") in asked
    assert all(u.startswith("https://huggingface.co/datasets/Rekin226/aquascope-gauges/") for u in asked)
    ctx = res["context"]
    assert ctx["completeness_by_variable"]["discharge"] == 1.0
    assert ctx["longest_gap_days"]["discharge"] == 0
    assert ctx["flagged_fraction"]["discharge"] == round(100 / len(index), 4)
    assert ctx["change_points"]["discharge"] == [1991]
    assert _row_for(res, "at_site_flood_frequency")["status"] == MARGINAL
    assert any(n.startswith("Discharge record (Archive on Hugging Face):") for n in res["notes"])
    assert json.loads(json.dumps(res))


def test_a_hub_404_falls_back_to_the_metadata_only_note(small_catalog, archive):
    with patch("urllib.request.urlopen", side_effect=_hub_has_nothing):
        res = explore.assess_site(51.415, -0.308, archive_hub=True)
    assert res["context"]["completeness_by_variable"] == {}
    note = next(n for n in res["notes"] if n.startswith("Record quality was not assessed"))
    assert "the Archive on Hugging Face has no usable file for it" in note
    assert _row_for(res, "at_site_flood_frequency")["status"] == DEFENSIBLE  # judged on the catalog span, as before


def test_a_hub_failure_or_a_corrupt_file_never_fails_the_reconnaissance(small_catalog, archive):
    with patch("urllib.request.urlopen", side_effect=TimeoutError("slow")):
        res = explore.assess_site(51.415, -0.308, archive_hub=True)
    assert res["context"]["completeness_by_variable"] == {} and res["sufficiency"]
    with patch("urllib.request.urlopen", return_value=_HubResponse(b"not a gzip file")):
        res = explore.assess_site(51.415, -0.308, archive_hub=True)
    assert res["context"]["completeness_by_variable"] == {} and res["sufficiency"]


def test_a_local_mirror_is_read_before_the_hub(small_catalog, archive, tmp_path, monkeypatch):
    _write_mirror(tmp_path, _daily_record())
    monkeypatch.setenv(explore.ARCHIVE_MIRROR_ENV, str(tmp_path))
    with patch("urllib.request.urlopen", side_effect=_hub_has_nothing) as urlopen:
        res = explore.assess_site(51.415, -0.308, archive_hub=True)
    assert res["context"]["completeness_by_variable"]["discharge"] == 1.0
    assert any(n.startswith("Discharge record (local Archive mirror):") for n in res["notes"])
    hub_reads = [c.args[0] for c in urlopen.call_args_list]
    assert explore._hub_url("uk_ea", "8496ce69", "discharge") not in hub_reads  # the Hub only for what is missing
