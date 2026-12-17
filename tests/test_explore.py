"""``aquascope.explore`` (#189): the (source, station) -> answer entry point behind the Explorer and MCP.

Collectors are replaced by fakes; the JSON contract the browser and the MCP
tools rely on is checked in CPython, exactly the code Pyodide runs.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from aquascope import explore as analysis
from aquascope.archive import catalog as catalog_mod
from aquascope.schemas.water_data import DataSource, StreamflowReading, WaterLevelReading


def _daily_flow(years: int = 30, seed: int = 7) -> pd.Series:
    idx = pd.date_range("1990-01-01", periods=int(365.25 * years), freq="D")
    rng = np.random.default_rng(seed)
    base = 50 + 30 * np.sin(np.arange(len(idx)) / 58.1)
    return pd.Series(np.exp(rng.normal(0, 0.5, len(idx))) * base, index=idx)


def test_full_export_preserves_long_records_and_original_precision():
    import io

    series = _daily_flow(90)
    out = analysis.analyze_series(series, "discharge", "m3/s")
    assert len(out["series"]["t"]) < out["n"] and out["series_downsampled"]
    with pytest.raises(ValueError, match="downsampled"):
        analysis.to_csv(out)
    exported = pd.read_csv(io.StringIO(analysis.to_csv(out, series=series)), float_precision="round_trip")
    assert len(exported) == len(series) == out["n"]
    np.testing.assert_array_equal(exported["discharge_m3_per_s"], series.to_numpy())
    pd.testing.assert_index_equal(pd.DatetimeIndex(exported["date"]).rename(None), series.index)


def test_snapshot_hash_distinguishes_values_beyond_display_precision():
    series = _daily_flow(1)
    changed = series.copy()
    changed.iloc[0] += 0.0000001
    before = analysis.analyze_series(series, "discharge", "m3/s")
    after = analysis.analyze_series(changed, "discharge", "m3/s")
    assert before["series"] == after["series"]
    assert before["data_snapshot"] != after["data_snapshot"]


def test_analyze_series_full_contract():
    s = _daily_flow(30)
    out = analysis.analyze_series(s, "discharge", "m3/s")
    json.dumps(out)  # must be JSON-safe
    assert out["variable"] == "discharge" and out["unit"] == "m3/s"
    assert out["n"] == len(s) and out["years"] == pytest.approx(30, abs=0.1)
    assert out["stats"]["max"] >= out["stats"]["mean"] >= out["stats"]["min"]
    assert len(out["series"]["t"]) == len(out["series"]["v"]) == len(s)
    assert out["series"]["t"][0] == "1990-01-01"
    assert 28 <= len(out["annual_max"]["year"]) <= 30
    assert out["fdc"]["q95"] < out["fdc"]["q50"] < out["fdc"]["q10"]
    ffa = out["ffa"]
    assert ffa["return_periods"] == [2, 5, 10, 25, 50, 100]
    g, lp3 = ffa["fits"]["gev_lmoments"], ffa["fits"]["lp3"]
    assert g["q"] == sorted(g["q"])  # return levels increase with T
    assert lp3["q"] == sorted(lp3["q"])
    assert all(lo <= q <= hi for q, (lo, hi) in zip(lp3["q"], lp3["ci"]))
    names = {m["name"] for m in out["methods"]}
    assert names >= {"Flow-duration curve", "GEV fitted by L-moments", "Log-Pearson III (Bulletin 17C style)"}
    assert out["trend"]["n_years"] >= 28 and out["trend"]["trend"] in ("increasing", "decreasing", "no trend")


def test_short_record_has_no_ffa_but_says_why():
    s = _daily_flow(3)
    out = analysis.analyze_series(s, "discharge", "m3/s")
    assert "ffa" not in out
    assert any("at least 10 complete years" in n for n in out["notes"])
    assert "fdc" in out  # FDC still fine on 3 years


def test_water_level_skips_flow_only_analytics():
    s = _daily_flow(20)
    out = analysis.analyze_series(s, "water_level", "m")
    assert "fdc" not in out and "ffa" not in out
    assert "trend" in out


def test_partial_years_are_dropped_from_annual_maxima():
    s = _daily_flow(12)
    s = s[s.index >= "1990-11-01"]  # first year has only two months
    am = analysis._annual_max(s)
    assert 1990 not in list(am.index.year)


def test_trend_slope_counts_a_missing_year_as_time():
    """#668: Sen's slope follows the calendar year, so a five-year gap in the record stays five years."""
    from aquascope.analysis.trends import sens_slope
    from aquascope.paint import sen_slope_years

    idx = pd.date_range("1960-01-01", "2019-12-31", freq="D")
    s = pd.Series(10.0 + 0.05 * (np.arange(len(idx)) / 365.25), index=idx)
    s = s[~s.index.year.isin(range(1985, 1990))]  # 55 complete years, five missing in the middle

    out = analysis.analyze_series(s, "discharge", "m3/s")
    annual_mean = s.resample("YS").mean().dropna()
    assert out["trend"]["n_years"] == 55
    assert out["trend"]["sens_slope_per_year"] == pytest.approx(
        sen_slope_years(annual_mean.index.year, annual_mean.to_numpy()), abs=1e-4
    )
    # On positions the same 55 years would be squeezed into 55 steps instead of 60 years of time.
    on_positions = sens_slope(annual_mean.to_numpy()).slope
    assert abs(out["trend"]["sens_slope_per_year"] - on_positions) > 0.01 * abs(on_positions)


def test_annual_maxima_carry_the_day_of_each_peak():
    s = _daily_flow(12)
    s.loc["1995-03-17"] = s.max() * 3  # a flood on a known day
    out = analysis.analyze_series(s, "discharge", "m3/s")
    am = out["annual_max"]
    assert len(am["date"]) == len(am["year"]) == len(am["v"])
    assert am["date"][am["year"].index(1995)] == "1995-03-17"
    assert all(d.startswith(str(y)) for y, d in zip(am["year"], am["date"]))
    json.dumps(out)


def test_records_to_series_handles_models():
    now = datetime(2026, 1, 1)
    recs = [
        StreamflowReading(source=DataSource.USGS, station_id="x", reading_datetime=now + timedelta(days=i),
                          discharge_cms=float(i + 1), source_type="in_situ")
        for i in range(3)
    ]
    s, var, unit = analysis._records_to_series(recs)
    assert var == "discharge" and unit == "m3/s" and list(s.values) == [1.0, 2.0, 3.0]
    lv = [WaterLevelReading(source=DataSource.UK_EA, station_id="y", reading_datetime=now, water_level=2.5)]
    s2, var2, unit2 = analysis._records_to_series(lv)
    assert var2 == "water_level" and unit2 == "m" and s2.iloc[0] == 2.5
    assert analysis._records_to_series([]) == (None, "", "")


class _FakeUSGS:
    def __init__(self, series):
        self._s = series
        self.calls = []

    def collect(self, **kw):
        self.calls.append(kw)
        if kw.get("parameter") != "00060":
            return []
        return [
            StreamflowReading(source=DataSource.USGS, station_id="USGS-1", reading_datetime=t.to_pydatetime(),
                              discharge_cms=float(v), source_type="in_situ")
            for t, v in self._s.items()
        ]


def test_analyze_station_usgs_end_to_end_with_fake_collector():
    fake = _FakeUSGS(_daily_flow(15))
    # The archive now mirrors this station: keep the test on the agency path it is about.
    with patch.object(analysis, "build_collector", return_value=fake), \
            patch("aquascope.archive.observations.fetch_archived_series", return_value=None):
        store = {}
        out = analysis.analyze_station("usgs", "USGS-01646500", years=15, store=store)
    assert fake.calls[0]["station_id"] == "USGS-01646500"  # the collector maps the id for NWIS / OGC itself
    assert out["source"] == "usgs" and out["agency"].startswith("U.S. Geological")
    assert out["license"] == "US-PD" and "public domain" in out["attribution"]
    assert out["n"] > 5000 and "ffa" in out
    assert isinstance(store["series"], pd.Series)
    csv = analysis.to_csv(out)
    assert csv.splitlines()[0] == "date,discharge_m3_per_s"
    assert csv.count("\n") == out["n"] + 1
    ci = analysis.flood_ci(store["series"])
    assert len(ci["q"]) == 6 and all(lo <= q <= hi for q, (lo, hi) in zip(ci["q"], ci["ci"]))
    assert ci["n_bootstrap"] == 1000
    assert isinstance(ci["n_bootstrap_discarded"], int) and ci["n_bootstrap_discarded"] >= 0
    assert ci["method"]["name"].startswith("GEV")


def test_analyze_station_reports_empty_source():
    class Empty:
        def collect(self, **kw):
            return []

    with patch.object(analysis, "build_collector", return_value=Empty()):
        out = analysis.analyze_station("usgs", "USGS-0", years=5)
    assert out["n"] == 0 and "no observations" in out["error"]


def test_uk_ea_measure_preference():
    class FakeClient:
        def get_json(self, path, params=None):
            return {"items": [{"measures": [
                {"@id": "http://x/measures/S-flow-min-86400-m3s-qualified", "parameter": "flow", "period": 86400,
                 "valueStatistic": {"@id": "http://x/def/core/minimum"}},
                {"@id": "http://x/measures/S-flow-m-86400-m3s-qualified", "parameter": "flow", "period": 86400,
                 "valueStatistic": {"@id": "http://x/def/core/mean"}},
                {"@id": "http://x/measures/S-level-i-900-m-qualified", "parameter": "level", "period": 900,
                 "valueStatistic": {"@id": "http://x/def/core/instantaneous"}},
            ]}]}

    class Fake:
        client = FakeClient()

    assert analysis._uk_ea_pick_measure(Fake(), "S") == ("S-flow-m-86400-m3s-qualified", "discharge")
    assert analysis._uk_ea_pick_measure(Fake(), "S", variable="water_level") == ("S-level-i-900-m-qualified",
                                                                                 "water_level")
    assert analysis._uk_ea_pick_measure(Fake(), "S", variable="precipitation") == (None, None)


def test_uk_ea_measure_variables_level_rain_and_boreholes():
    """Real EA shapes: level sites publish daily max/min + 15-min; rain gauges daily totals;
    boreholes 'level' in mAOD with manual dips (period None) and sometimes a logger."""
    measures = [
        {"@id": "http://x/measures/L-level-max-86400-m-qualified", "parameter": "level", "period": 86400,
         "valueStatistic": {"@id": "http://x/def/core/maximum"}, "unitName": "m"},
        {"@id": "http://x/measures/L-level-min-86400-m-qualified", "parameter": "level", "period": 86400,
         "valueStatistic": {"@id": "http://x/def/core/minimum"}, "unitName": "m"},
        {"@id": "http://x/measures/L-level-i-900-m-qualified", "parameter": "level", "period": 900,
         "valueStatistic": {"@id": "http://x/def/core/instantaneous"}, "unitName": "m"},
        {"@id": "http://x/measures/L-rainfall-t-86400-mm-qualified", "parameter": "rainfall", "period": 86400,
         "valueStatistic": {"@id": "http://x/def/core/total"}, "unitName": "mm"},
        {"@id": "http://x/measures/L-gw-dipped-i-mAOD-qualified", "parameter": "level", "period": None,
         "valueStatistic": {"@id": "http://x/def/core/instantaneous"}, "unitName": "mAOD"},
        {"@id": "http://x/measures/L-gw-logged-i-900-mAOD-qualified", "parameter": "level", "period": 900,
         "valueStatistic": {"@id": "http://x/def/core/instantaneous"}, "unitName": "mAOD"},
    ]

    class FakeClient:
        def get_json(self, path, params=None):
            return {"items": [{"measures": measures}]}

    class Fake:
        client = FakeClient()

    pick = analysis._uk_ea_pick_measure
    assert pick(Fake(), "L") == ("L-level-max-86400-m-qualified", "water_level")  # no flow: level, daily max
    assert pick(Fake(), "L", variable="precipitation") == ("L-rainfall-t-86400-mm-qualified", "precipitation")
    assert pick(Fake(), "L", variable="groundwater_level") == ("L-gw-dipped-i-mAOD-qualified", "groundwater_level")
    assert pick(Fake(), "L", variable="discharge") == (None, None)


def test_fetch_series_variable_selection():
    """USGS: the requested variable maps to the parameter code and feet become metres; asking for a
    variable the station lacks yields an empty result rather than another variable."""
    calls = []

    class FakeUSGS:
        def collect(self, **kw):
            calls.append(kw["parameter"])
            if kw["parameter"] == "00065":
                return [WaterLevelReading(source=DataSource.USGS, station_id="1", reading_datetime=datetime(2020, 1, 1)
                                          + timedelta(days=i), water_level=10.0, unit="ft") for i in range(20)]
            return []

    with patch.object(analysis, "build_collector", return_value=FakeUSGS()):
        out = analysis.fetch_series("usgs", "USGS-1", years=1, prefer_archive=False)
        assert calls == ["00060", "00065"] and out["variable"] == "water_level"
        assert out["unit"] == "m" and out["series"].iloc[0] == pytest.approx(3.048)
        calls.clear()
        out = analysis.fetch_series("usgs", "USGS-1", years=1, prefer_archive=False, variable="water_level")
        assert calls == ["00065"] and out["variable"] == "water_level"
        calls.clear()
        out = analysis.fetch_series("usgs", "USGS-1", years=1, prefer_archive=False, variable="discharge")
        assert calls == ["00060"] and out["series"] is None and out["variable"] == ""


def test_trend_uses_the_records_own_sampling():
    """A 40-year monthly borehole record gets a trend; the annual maxima stay daily-coverage gated."""
    idx = pd.date_range("1985-01-15", periods=12 * 40, freq="MS")
    s = pd.Series(np.linspace(30, 32, len(idx)) + np.sin(np.arange(len(idx)) / 2), index=idx)
    out = analysis.analyze_series(s, "groundwater_level", "m")
    assert out["annual_max"]["year"] == []
    assert out["trend"]["n_years"] == 40 and out["trend"]["trend"] == "increasing"
    assert "ffa" not in out and not any("Flood" in n for n in out["notes"])


def test_unknown_source_raises():
    with pytest.raises(ValueError):
        analysis.fetch_series("nope", "1")


# ── the record window (#270) ────────────────────────────────────────────────
#
# The Thames at Kingston is catalogued from 1883 and was served from 1986,
# because every face asked for the last 40 years while the note said "full
# period requested". The default now asks for the whole record, an explicit
# ``years`` is a cap, and the note says what was asked for and what came back.


def _today():
    return datetime.now(timezone.utc).date()


class _RecordingUKEA:
    """A uk_ea fake with one daily flow measure; records the window it was asked for."""

    def __init__(self, series):
        self._s = series
        self.calls = []
        self.client = self  # _uk_ea_pick_measure reads collector.client.get_json

    def get_json(self, path, params=None):
        return {"items": [{"measures": [
            {"@id": "http://x/measures/K-flow-m-86400-m3s-qualified", "parameter": "flow", "period": 86400,
             "valueStatistic": {"@id": "http://x/def/core/mean"}},
        ]}]}

    def collect(self, **kw):
        self.calls.append(kw)
        s = self._s
        if kw.get("min_date"):
            s = s[s.index >= kw["min_date"]]
        return [
            StreamflowReading(source=DataSource.UK_EA, station_id="K", reading_datetime=t.to_pydatetime(),
                              discharge_cms=float(v), source_type="in_situ")
            for t, v in s.items()
        ]


def test_the_default_window_is_the_full_catalog_record():
    fake = _RecordingUKEA(_daily_flow(30))  # served from 1990
    with patch.object(analysis, "build_collector", return_value=fake):
        out = analysis.fetch_series("uk_ea", "K", prefer_archive=False, period_start="1883-10-01")
    assert fake.calls[0]["min_date"] == "1883-10-01" and fake.calls[0]["max_items"] is None
    assert out["requested"] == {"start": "1883-10-01", "end": _today().isoformat(), "years": None,
                                "catalog_start": "1883-10-01"}
    assert "full record requested (from 1883-10-01" in out["note"]
    assert "the served record starts 1990-01-01" in out["note"]  # honest about what came back


def test_the_catalog_at_hand_supplies_the_start_when_the_caller_does_not(monkeypatch, tmp_path):
    monkeypatch.setenv("AQUASCOPE_CACHE_DIR", str(tmp_path))  # no cached copy on disk
    catalog_mod.set_catalog([{"source": "uk_ea", "station_id": "K", "period_start": "1883-10-01T00:00:00",
                              "period_end": None}])
    try:
        fake = _RecordingUKEA(_daily_flow(5))
        with patch.object(analysis, "build_collector", return_value=fake):
            out = analysis.fetch_series("uk_ea", "K", prefer_archive=False)
    finally:
        catalog_mod.set_catalog(None)
    assert fake.calls[0]["min_date"] == "1883-10-01" and out["requested"]["catalog_start"] == "1883-10-01"


def test_without_a_catalog_the_window_is_generous_and_the_note_says_why(monkeypatch, tmp_path):
    monkeypatch.setenv("AQUASCOPE_CACHE_DIR", str(tmp_path))
    catalog_mod.set_catalog(None)
    fake = _RecordingUKEA(_daily_flow(5))
    with patch.object(analysis, "build_collector", return_value=fake):
        out = analysis.fetch_series("uk_ea", "K", prefer_archive=False)
    asked = date.fromisoformat(fake.calls[0]["min_date"])
    assert (_today() - asked).days >= (analysis.FULL_RECORD_YEARS - 1) * 365
    assert "the catalog has no start date" in out["note"] and out["requested"]["catalog_start"] is None


def test_an_explicit_years_cap_still_limits_the_window():
    fake = _RecordingUKEA(_daily_flow(30))
    with patch.object(analysis, "build_collector", return_value=fake):
        out = analysis.fetch_series("uk_ea", "K", years=10, prefer_archive=False, period_start="1883-10-01")
    asked = date.fromisoformat(fake.calls[0]["min_date"])
    assert abs((_today() - asked).days - 10 * 365.25) < 2
    assert out["requested"]["years"] == 10 and "last 10 years requested" in out["note"]
    assert "only the last 10 years were requested" in out["note"]


def test_analyze_station_asks_usgs_for_the_whole_catalog_span():
    fake = _FakeUSGS(_daily_flow(15))
    with patch.object(analysis, "build_collector", return_value=fake), \
            patch("aquascope.archive.observations.fetch_archived_series", return_value=None):
        out = analysis.analyze_station("usgs", "USGS-1", period_start="1930-01-01")
    assert fake.calls[0]["days"] == (_today() - date(1930, 1, 1)).days
    assert out["requested"]["years"] is None and out["requested"]["start"] == "1930-01-01"
    assert "full record requested" in out["fetch_note"] and "served record starts 1990-01-01" in out["fetch_note"]
    assert out["ffa"]["n_years"] >= 13


def test_the_archive_copy_is_served_whole_by_default_and_capped_on_request():
    idx = pd.date_range(end=_today(), periods=int(365.25 * 30), freq="D")
    hit = pd.Series(np.linspace(1, 2, len(idx)), index=idx)
    agency = _FakeUSGS(pd.Series(dtype="float64"))  # the agency has nothing earlier: the archive copy stands
    with patch("aquascope.archive.observations.fetch_archived_series", return_value=hit), \
            patch.object(analysis, "build_collector", return_value=agency):
        whole = analysis.fetch_series("usgs", "USGS-1", period_start="1930-01-01")
        capped = analysis.fetch_series("usgs", "USGS-1", years=5, period_start="1930-01-01")
    assert len(whole["series"]) == len(hit) and "full record requested" in whole["note"]
    assert f"the served record starts {idx[0].date().isoformat()}" in whole["note"]
    assert (_today() - capped["series"].index.min().date()).days <= 5 * 365.25 + 1
    assert "last 5 years requested" in capped["note"]


def test_cwa_is_capped_and_says_it_did_not_ask_for_the_full_record():
    class FakeCWA:
        def __init__(self):
            self.calls = []

        def collect(self, **kw):
            self.calls.append(kw)
            return []

    fake = FakeCWA()
    with patch.object(analysis, "build_collector", return_value=fake):
        out = analysis.fetch_series("taiwan_cwa", "466920", prefer_archive=False, period_start="1896-01-01")
    asked = date.fromisoformat(fake.calls[0]["start"])
    assert abs((_today() - asked).days - analysis.CWA_MAX_YEARS * 365.25) < 2
    assert "not the full record" in out["note"] and out["requested"]["years"] == analysis.CWA_MAX_YEARS


def test_a_long_record_analyses_quickly():
    """150 years of daily flow (about 55k rows) must not make the click-to-chart wait noticeable."""
    idx = pd.date_range("1876-01-01", periods=int(365.25 * 150), freq="D")
    rng = np.random.default_rng(1)
    s = pd.Series(np.exp(rng.normal(0, 0.5, len(idx))) * 50, index=idx)
    analysis.analyze_series(s[:400], "discharge", "m3/s")  # warm the lazy imports
    t0 = time.perf_counter()
    out = analysis.analyze_series(s, "discharge", "m3/s")
    assert time.perf_counter() - t0 < 5.0
    assert out["ffa"]["n_years"] == 150 and len(out["series"]["t"]) <= 25_000


def test_catalog_period_reads_the_rows_at_hand_and_never_downloads(monkeypatch, tmp_path):
    monkeypatch.setenv("AQUASCOPE_CACHE_DIR", str(tmp_path))
    catalog_mod.set_catalog(None)
    with patch("aquascope.archive.catalog._download", side_effect=AssertionError("must not download")):
        assert catalog_mod.catalog_period("uk_ea", "K") == (None, None)
        catalog_mod.set_catalog([{"source": "uk_ea", "station_id": "K", "period_start": "1883-10-01",
                                  "period_end": "2026-08-19"}])
        try:
            assert catalog_mod.catalog_period("uk_ea", "K") == ("1883-10-01", "2026-08-19")
            assert catalog_mod.catalog_period("uk_ea", "nope") == (None, None)
        finally:
            catalog_mod.set_catalog(None)


def test_catalog_period_uses_a_cached_copy_whatever_its_age(monkeypatch, tmp_path):
    monkeypatch.setenv("AQUASCOPE_CACHE_DIR", str(tmp_path))
    catalog_mod.set_catalog(None)
    gj = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": {"type": "Point", "coordinates": [-0.31, 51.41]},
        "properties": {"source": "uk_ea", "station_id": "K", "period_start": "1883-10-01", "period_end": None},
    }]}
    dest = tmp_path / "Rekin226__aquascope-gauges.geojson"
    dest.write_text(json.dumps(gj), encoding="utf-8")
    old = time.time() - 30 * 86400  # older than the download TTL: still read, never refreshed here
    os.utime(dest, (old, old))
    with patch("aquascope.archive.catalog._download", side_effect=AssertionError("must not download")):
        assert catalog_mod.catalog_period("uk_ea", "K") == ("1883-10-01", None)


#: Catalog sources whose stations reach the Explorer map but whose click still
#: raises "no Explorer fetch path yet". BOM and ANA were the last two. Keep it
#: empty: adding a source here means shipping pins a user can click and get an
#: error from.
EXPLORER_FETCH_GAPS: set[str] = set()


def test_every_catalog_source_has_an_explorer_fetch_path():
    """A source that lists stations puts pins on the map, so a click must reach a fetch path.

    Both Greek sources shipped catalog-only first and every click raised
    "no Explorer fetch path yet". This is the guard against the next one, and
    EXPLORER_FETCH_GAPS is the standing list of the ones still broken.
    """
    from aquascope.registry import station_sources

    broken = set()
    for source in station_sources():
        try:
            with patch.object(analysis, "build_collector", return_value=_NoRecords()):
                out = analysis.fetch_series(source, "x", years=1, prefer_archive=False)
        except ValueError as exc:
            if "no Explorer fetch path" not in str(exc):
                raise
            broken.add(source)
            continue
        assert out["note"], f"{source} produced no provenance note"
        assert source in analysis.DIRECT_FETCH_SOURCES, f"{source} has a fetch path but is not in DIRECT_FETCH_SOURCES"

    assert broken == EXPLORER_FETCH_GAPS, (
        f"Explorer fetch paths drifted. Newly broken: {sorted(broken - EXPLORER_FETCH_GAPS)}; "
        f"now fixed (remove from EXPLORER_FETCH_GAPS): {sorted(EXPLORER_FETCH_GAPS - broken)}"
    )


class _NoRecords:
    """Answers every collector call with an empty record list."""

    def collect(self, **kw):
        return []

    def stations(self, **kw):
        return []


def test_greek_sources_push_the_window_down_and_try_variables_in_order():
    """Both Greek collectors filter server-side, so start/end must reach them."""
    seen = []

    class FakeGreece:
        def collect(self, **kw):
            seen.append((kw["variable"], kw["station_ids"], kw["start"] is not None, kw["end"] is not None))
            return []

    for source in ("greece_hydroscope", "greece_openhi"):
        seen.clear()
        with patch.object(analysis, "build_collector", return_value=FakeGreece()):
            analysis.fetch_series(source, "100200045", years=2, prefer_archive=False)
        assert [v for v, *_ in seen] == ["discharge", "water_level", "precipitation"], source
        assert all(ids == ["100200045"] and has_start and has_end for _, ids, has_start, has_end in seen), source


def _bom_client(level_only: bool = True):
    """A KiWIS stand-in: A4261794 lists level series only, and a level value is stamped 00:30 local time."""
    from unittest.mock import MagicMock

    header = ["station_name", "station_no", "station_id", "ts_id", "ts_name", "parametertype_id",
              "parametertype_name"]
    calls = []

    def get_json(url, params=None, **kw):
        calls.append(dict(params or {}))
        if params["request"] == "getTimeseriesList":
            if params["parametertype_name"] == "Water Course Discharge" and level_only:
                return ["No matches."]
            return [header, ["Paris Creek Tributary", "A4261794", "30629532", "763742010",
                             params["ts_name"], "11763", params["parametertype_name"]]]
        return [{
            "ts_id": params["ts_id"], "station_latitude": "-35.215647", "station_longitude": "138.833176",
            "ts_unitsymbol": "m", "columns": "Timestamp,Value,Quality Code",
            "data": [["2021-06-10T00:30:00.000+10:00", None, -1],
                     ["2021-06-11T00:30:00.000+10:00", 0.92, 140],
                     ["2021-06-12T00:30:00.000+10:00", 0.916, 140]],
        }]

    client = MagicMock()
    client.get_json.side_effect = get_json
    return client, calls


def test_bom_fetches_the_daily_mean_and_falls_back_to_level():
    """A BOM gauge often carries level only (A4261794): discharge comes back empty and level is served."""
    from aquascope.collectors.bom import BOMCollector

    client, calls = _bom_client()
    with patch.object(analysis, "build_collector", return_value=BOMCollector(client=client)):
        out = analysis.fetch_series("bom", "A4261794", prefer_archive=False, period_start="2021-06-01")
    assert out["variable"] == "water_level" and out["unit"] == "m"
    s = out["series"]
    assert list(s.index) == [pd.Timestamp("2021-06-11"), pd.Timestamp("2021-06-12")]  # by day, the null dropped
    assert s.iloc[0] == pytest.approx(0.92)
    lists = [c for c in calls if c["request"] == "getTimeseriesList"]
    assert [c["parametertype_name"] for c in lists] == ["Water Course Discharge", "Water Course Level"]
    assert all(c["ts_name"] == "DMQaQc.Merged.DailyMean.24HR" for c in lists)
    values = next(c for c in calls if c["request"] == "getTimeseriesValues")
    assert values["from"] == "2021-06-01" and values["to"] == out["requested"]["end"]
    assert "BOM Water Data Online" in out["note"] and "trails real time" in out["note"]

    # Asked for discharge only, a level-only gauge has no record of it.
    client, _ = _bom_client()
    with patch.object(analysis, "build_collector", return_value=BOMCollector(client=client)):
        out = analysis.fetch_series("bom", "A4261794", prefer_archive=False, variable="discharge", years=5)
    assert out["series"] is None and out["variable"] == ""


def test_bom_cannot_be_reached_from_the_browser(monkeypatch):
    """KiWIS answers a request carrying an Origin header with 403; the card must say so, not "no data"."""
    monkeypatch.setattr(analysis, "IS_EMSCRIPTEN", True)
    with patch.object(analysis, "build_collector", return_value=_AgencyMustNotBeCalled()), \
         pytest.raises(analysis.BrowserUnreachableError) as err:
        analysis.fetch_series("bom", "A4261794")
    assert "does not mirror BOM Water Data Online" in str(err.value)
    assert "publishes no terms" not in str(err.value)  # BOM is CC BY 3.0 AU; it is just not harvested


_ANA_XML = """<?xml version="1.0" encoding="utf-8"?>
<DataTable xmlns="http://MRCS/">
  <diffgr:diffgram xmlns:msdata="urn:schemas-microsoft-com:xml-msdata" \
xmlns:diffgr="urn:schemas-microsoft-com:xml-diffgram-v1">
    <DocumentElement xmlns="">
      <SerieHistorica diffgr:id="SerieHistorica1" msdata:rowOrder="0">
        <EstacaoCodigo>58880001</EstacaoCodigo>
        <NivelConsistencia>2</NivelConsistencia>
        <DataHora>1973-01-01 00:00:00</DataHora>
        <{p}01>1087.38</{p}01>
        <{p}02>1192.48</{p}02>
      </SerieHistorica>
      <SerieHistorica diffgr:id="SerieHistorica2" msdata:rowOrder="1">
        <EstacaoCodigo>58880001</EstacaoCodigo>
        <NivelConsistencia>1</NivelConsistencia>
        <DataHora>1973-01-01 00:00:00</DataHora>
        <{p}01>9999</{p}01>
      </SerieHistorica>
    </DocumentElement>
  </diffgr:diffgram>
</DataTable>
"""

_ANA_NO_DATA = """<?xml version="1.0" encoding="utf-8"?>
<DataTable xmlns="http://MRCS/">
  <diffgr:diffgram xmlns:diffgr="urn:schemas-microsoft-com:xml-diffgram-v1">
    <DocumentElement xmlns=""><ErrorTable><Error>Sem dados para esta estação (Código: 80360600) no período \
solicitado!</Error></ErrorTable></DocumentElement>
  </diffgr:diffgram>
</DataTable>
"""


def _ana_collector(answers: dict[str, str]):
    """ANA with no credentials: only the conventional network answers, and the catalog must not be paged."""
    from unittest.mock import MagicMock

    from aquascope.collectors.brazil_ana import BrazilANACollector

    calls = []

    def get_text(path, params=None, **kw):
        calls.append(dict(params or {}))
        return answers.get(params["tipoDados"], _ANA_NO_DATA)

    legacy = MagicMock()
    legacy.get_text.side_effect = get_text
    main = MagicMock()
    return BrazilANACollector(client=main, legacy_client=legacy), calls


def test_ana_reads_the_conventional_network_without_credentials(monkeypatch):
    monkeypatch.delenv("ANA_HIDROWEB_IDENTIFICADOR", raising=False)
    monkeypatch.delenv("ANA_HIDROWEB_SENHA", raising=False)
    c, calls = _ana_collector({"3": _ANA_XML.format(p="Vazao")})
    with patch.object(analysis, "build_collector", return_value=c):
        out = analysis.fetch_series("brazil_ana", "58880001", prefer_archive=False, period_start="1970-01-01")
    assert out["variable"] == "discharge" and out["unit"] == "m3/s"
    s = out["series"]
    assert list(s.index) == [pd.Timestamp("1973-01-01"), pd.Timestamp("1973-01-02")]
    assert s.iloc[0] == pytest.approx(1087.38)  # the reviewed (Consistido) month wins over the provisional one
    assert calls == [{"codEstacao": "58880001", "tipoDados": "3", "nivelConsistencia": "",
                      "dataInicio": "1970-01-01", "dataFim": out["requested"]["end"]}]
    assert "HidroSerieHistorica" in out["note"] and "months behind" in out["note"]
    assert not c.client.get_json.called  # enrichment would page the whole SNIRH catalog (and swallow a failure)


def test_ana_falls_back_to_stage_and_says_when_there_is_nothing(monkeypatch):
    monkeypatch.delenv("ANA_HIDROWEB_IDENTIFICADOR", raising=False)
    c, calls = _ana_collector({"1": _ANA_XML.format(p="Cota")})
    with patch.object(analysis, "build_collector", return_value=c):
        out = analysis.fetch_series("brazil_ana", "58880001", prefer_archive=False, years=60)
    assert [p["tipoDados"] for p in calls] == ["3", "1"]
    assert out["variable"] == "water_level" and out["series"].iloc[0] == pytest.approx(10.8738)  # cm -> m

    # A water-quality telemetry station (80360600 CUBATÃO) has no conventional record at all.
    c, _ = _ana_collector({})
    with patch.object(analysis, "build_collector", return_value=c):
        out = analysis.fetch_series("brazil_ana", "80360600", prefer_archive=False, years=10)
    assert out["series"] is None and "water-quality networks only have no record here" in out["note"]


class _AgencyMustNotBeCalled:
    def __getattr__(self, name):  # pragma: no cover - only reached on failure
        raise AssertionError("the agency must not be called from the browser")


def test_browser_unreachable_source_says_so_instead_of_empty(monkeypatch):
    """In the browser, a source the page cannot call is not an empty record (#408).

    Hydroscope's API refuses cross-origin calls and is plain http, so the
    worker's request died before any data moved and the card said "no
    observations". The card must say what is wrong and where the record is.
    """
    monkeypatch.setattr(analysis, "IS_EMSCRIPTEN", True)
    with patch.object(analysis, "build_collector", return_value=_AgencyMustNotBeCalled()), \
         patch("aquascope.archive.observations.fetch_archived_series", return_value=None):
        out = analysis.analyze_station("greece_hydroscope", "100010020")
    assert out["n"] == 0 and out["browser_unreachable"] is True
    assert "cannot be reached from a browser" in out["error"]
    assert "pip install aquascope" in out["error"] and "100010020" in out["error"]
    assert "not mirrored" in out["error"]  # Hydroscope has no licence, so no archive either

    # A mirrored source that the archive has not reached yet says that instead.
    with patch.object(analysis, "build_collector", return_value=_AgencyMustNotBeCalled()), \
         patch("aquascope.archive.observations.fetch_archived_series", return_value=None):
        out = analysis.analyze_station("greece_openhi", "8425")
    assert out["browser_unreachable"] is True and "no mirrored file for this station yet" in out["error"]

    # Outside the browser nothing changes: the agency is asked as before.
    monkeypatch.setattr(analysis, "IS_EMSCRIPTEN", False)

    class _Empty:
        def collect(self, **kw):
            return []

    with patch.object(analysis, "build_collector", return_value=_Empty()):
        out = analysis.fetch_series("greece_hydroscope", "100010020", years=1, prefer_archive=False)
    assert out["series"] is None and "Hydroscope" in out["note"]


def test_browser_unreachable_but_mirrored_source_reads_the_archive(monkeypatch):
    """OpenHi is mirrored, so in the browser the Explorer serves the archive and never calls the agency (#408)."""
    monkeypatch.setattr(analysis, "IS_EMSCRIPTEN", True)
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"]), name="value")
    with patch.object(analysis, "build_collector", return_value=_AgencyMustNotBeCalled()), \
         patch("aquascope.archive.observations.fetch_archived_series", return_value=s) as archived:
        out = analysis.fetch_series("greece_openhi", "8425")
    assert out["series"] is not None and out["variable"] == "discharge"
    assert "From the AquaScope archive" in out["note"]
    assert archived.call_args[0][:3] == ("greece_openhi", "8425", "discharge")


def test_fetch_series_skips_the_usgs_area_lookup():
    """The series drops the drainage area, so its one-request-per-station lookup is turned off (harvest 429s)."""
    from unittest.mock import MagicMock, patch

    import aquascope.explore as ex

    fake = MagicMock()
    fake.collect.return_value = []
    with patch("aquascope.explore.build_collector", return_value=fake):
        try:
            ex.fetch_series("usgs", "USGS-01013500", years=5, prefer_archive=False, variable="discharge")
        except Exception:  # noqa: BLE001 - an empty record may raise; the flag is what is under test
            pass
    assert fake.lookup_catchment_area is False
