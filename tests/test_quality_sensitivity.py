"""Suspect-day comparisons retain provenance and the existing annual coverage rule."""

import json

import numpy as np
import pandas as pd
import pytest

from aquascope import explore
from aquascope.schemas.water_data import StreamflowReading
from aquascope.studio.deliverables import tables
from aquascope.studio.roles.analysts import analyze_station_full


def _record():
    dates = pd.date_range("2000-01-01", "2011-12-31")
    values = pd.Series(10.0 + np.sin(np.arange(len(dates)) / 20), index=dates)
    for i, year in enumerate(range(2000, 2012)):
        values.loc[f"{year}-04-01"] = 100.0 + i * 11
    flags = ["approved"] * len(dates)
    flags[dates.get_loc(pd.Timestamp("2010-04-01"))] = "suspect"
    return values, flags


def _metadata(series, flags):
    series.attrs["quality_flags"] = {
        t.isoformat(): {"quality": flag, "quality_raw": "Ice affected" if flag == "suspect" else None}
        for t, flag in zip(series.index, flags)
    }


def test_collector_flags_follow_last_duplicate_value_after_timestamp_normalization():
    readings = [
        StreamflowReading(
            source="usgs",
            station_id="x",
            source_type="in_situ",
            reading_datetime=t,
            discharge_cms=q,
            quality=flag,
            quality_raw=raw,
        )
        for t, q, flag, raw in [
            ("2020-01-02T00:00:00Z", 2, "approved", "Approved"),
            ("2020-01-01T19:00:00-05:00", 7, "suspect", "Ice, revised"),
            ("2020-01-01T00:00:00Z", 1, "provisional", "Provisional"),
        ]
    ]
    series, _, _ = explore._records_to_series(readings)
    assert series.tolist() == [1, 7]
    flags = series.attrs["quality_flags"]
    assert flags["2020-01-02T00:00:00"] == {"quality": "suspect", "quality_raw": "Ice, revised"}


def test_analyst_keeps_flags_aligned_after_missing_values_and_sorting(monkeypatch):
    values, flags = _record()
    _metadata(values, flags)
    values.loc["2001-01-02"] = np.nan
    values = values.iloc[::-1]
    monkeypatch.setattr(
        explore,
        "fetch_series",
        lambda *a, **k: {
            "series": values,
            "variable": "discharge",
            "unit": "m3/s",
            "note": "offline",
        },
    )
    result = analyze_station_full("usgs", "x")
    obs = result["observations"]
    suspect = obs["t"].index("2010-04-01T00:00:00")
    assert obs["quality"][suspect] == "suspect" and obs["quality_raw"][suspect] == "Ice affected"
    assert len(obs["t"]) == len(obs["quality"]) == len(values) - 1


def test_record_table_retains_quality_and_raw_text_without_changing_old_tables():
    old = {"t": ["2000-01-01"], "v": [4.0]}
    assert tables.make("series", {"observations": old}) == (["datetime", "value"], [["2000-01-01", 4.0]])
    flagged = {**old, "quality": ["suspect"], "quality_raw": ["Ice, provisional"]}
    columns, rows = tables.make("series", {"observations": flagged})
    assert columns == ["datetime", "value", "quality", "quality_raw"]
    assert rows[0][-2:] == ["suspect", "Ice, provisional"]


def test_suspect_day_refits_real_peaks_and_keeps_provisional_estimated_unknown():
    from aquascope.robustness import flood_quality_sensitivity

    values, flags = _record()
    flags[0:3] = ["provisional", "estimated", "unknown"]
    _metadata(values, flags)
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert result["status"] == "available"
    assert result["excluded_days"] == 1
    assert result["retained_quality_counts"]["provisional"] == 1
    assert result["retained_quality_counts"]["estimated"] == 1
    assert result["retained_quality_counts"]["unknown"] == 1
    assert result["rows"][0]["n"] == result["rows"][1]["n"] == 12
    from aquascope.hydrology.flood_frequency import fit_gev_lmoments

    without = values.copy()
    without.loc["2010-04-01"] = np.nan
    expected = fit_gev_lmoments(explore._annual_max(without), return_periods=[25]).return_periods[25]
    assert result["rows"][1]["value"] == pytest.approx(expected)
    json.dumps(result, allow_nan=False)


def test_filtering_rechecks_292_day_calendar_year_coverage():
    from aquascope.robustness import flood_quality_sensitivity

    values, flags = _record()
    values.loc["2005"] = np.nan
    values.loc[pd.date_range("2005-01-01", periods=292)] = 10.0
    flags[values.index.get_loc(pd.Timestamp("2005-01-01"))] = "suspect"
    _metadata(values, flags)
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert result["rows"][0]["n"] == 12 and result["rows"][1]["n"] == 11
    assert result["years_lost_after_exclusion"] == [2005]


@pytest.mark.parametrize("metadata", [False, True])
def test_missing_or_all_unknown_flags_are_explicitly_unavailable(metadata):
    from aquascope.robustness import flood_quality_sensitivity

    values, _ = _record()
    if metadata:
        _metadata(values, ["unknown"] * len(values))
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert result["status"] == "unavailable" and result["reason"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("estimator", ["gev_lmoments", "lp3", "gev_bootstrap"])
def test_the_same_real_point_estimator_and_excluded_years_are_used(estimator):
    from aquascope.hydrology.flood_frequency import fit_gev, fit_gev_lmoments, fit_lp3
    from aquascope.robustness import flood_quality_sensitivity

    values, flags = _record()
    _metadata(values, flags)
    peaks = explore._annual_max(values).drop(pd.Timestamp("2002-01-01"))
    fitter = {"gev_lmoments": fit_gev_lmoments, "lp3": fit_lp3, "gev_bootstrap": fit_gev}[estimator]
    options = {"ci_level": None} if estimator == "gev_bootstrap" else {}
    expected = fitter(peaks, return_periods=[25], **options).return_periods[25]
    result = flood_quality_sensitivity(
        values,
        return_period=25,
        estimator=estimator,
        exclude_years=[2002],
        reported_value=explore._clean(expected),
        reported_years=peaks.index.year.tolist(),
    )
    assert result["status"] == "available", result
    assert result["rows"][0]["value"] == pytest.approx(expected)
    assert all(2002 not in row["years"] for row in result["rows"])


@pytest.mark.parametrize("which", ["value", "years", "snapshot"])
def test_a_baseline_that_does_not_reproduce_the_report_is_unavailable(which):
    from aquascope.robustness import flood_quality_sensitivity

    values, flags = _record()
    _metadata(values, flags)
    options = {
        "value": {"reported_value": 9e9},
        "years": {"reported_years": [1980]},
        "snapshot": {"reported_snapshot": "sha256:another-record"},
    }[which]
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments", **options)
    assert result["status"] == "unavailable" and result["reason"]
    assert not result["rows"]


def test_all_suspect_or_too_few_eligible_years_are_explicitly_unavailable():
    from aquascope.robustness import flood_quality_sensitivity

    values, _ = _record()
    _metadata(values, ["suspect"] * len(values))
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert result["status"] == "unavailable" and result["sample_years"]["exclude_suspect_days"] == []
    assert result["excluded_days"] == len(values)
    values, flags = _record()
    _metadata(values, flags)
    result = flood_quality_sensitivity(
        values, return_period=25, estimator="gev_lmoments", exclude_years=[2000, 2001, 2002]
    )
    assert result["status"] == "unavailable" and "ten" in result["reason"]


def test_quality_digest_changes_without_changing_the_numeric_snapshot():
    from aquascope.robustness import flood_quality_sensitivity

    values, flags = _record()
    _metadata(values, flags)
    before = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    flags[0] = "estimated"
    _metadata(values, flags)
    after = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert before["quality_digest"] != after["quality_digest"]
    assert before["rows"] == after["rows"]


def _workspace(estimator="gev_lmoments"):
    from aquascope.hydrology.flood_frequency import fit_gev
    from aquascope.robustness import retained_quality
    from aquascope.studio.workspace import Workspace

    values, flags = _record()
    _metadata(values, flags)
    payload = explore.analyze_series(values, "discharge", "m3/s", return_periods=[25], exclude_years=[2002])
    payload.update(source="usgs", station_id="x")
    if estimator == "gev_bootstrap":
        peaks = explore._annual_max(values).drop(pd.Timestamp("2002-01-01"))
        q = fit_gev(peaks, return_periods=[25], ci_level=None).return_periods[25]
        payload["ffa"]["fits"][estimator] = {"q": [explore._clean(q)]}
    payload["observations"] = {
        "t": [t.isoformat() for t in values.index],
        "v": values.tolist(),
        **retained_quality(values),
    }
    ws = Workspace(
        status="done",
        run={
            "ok": True,
            "results": [
                {"id": "fit", "tool": "flood_frequency", "result": payload},
            ],
        },
    )
    ws.brief.intake["return_period"] = 25
    ws.desk = {"estimator": estimator}
    ws.artifacts = tables.tables_for("fit", "flood_frequency", payload, names=["series"])
    return ws, payload


@pytest.mark.parametrize("estimator", ["gev_lmoments", "lp3", "gev_bootstrap"])
def test_desk_uses_the_exact_stored_step_and_does_not_change_the_headline(estimator, monkeypatch):
    import copy

    from aquascope.studio import desk

    ws, payload = _workspace(estimator)
    before = copy.deepcopy(payload)
    other = {**payload, "observations": {"t": ["1970-01-01"], "v": [999999]}}
    ws.run["results"].insert(0, {"id": "earlier", "tool": "analyze_station", "result": other})
    ws.artifacts.extend(tables.tables_for("earlier", "analyze_station", other, names=["series"]))
    monkeypatch.setattr(explore, "fetch_series", lambda *a, **k: pytest.fail("No new fetch is allowed"))
    view = desk.view(ws)
    result = view["quality_sensitivity"]
    assert result["status"] == "available", result
    assert result["record_artifact"] == "tab-fit-series" and result["record_sha256"]
    assert result["exclude_years"] == [2002]
    assert any(row["case"] == "Exclude suspect days" for row in view["sensitivity"])
    assert payload == before
    json.dumps(view, allow_nan=False)


def test_desk_view_computes_quality_once_and_survives_a_bad_record(monkeypatch):
    from aquascope.studio import desk

    ws, _ = _workspace()
    calls = []
    original = desk._quality_sensitivity

    def count(workspace):
        calls.append(1)
        return original(workspace)

    monkeypatch.setattr(desk, "_quality_sensitivity", count)
    assert desk.view(ws)["quality_sensitivity"]["status"] == "available"
    assert len(calls) == 1
    ws.artifacts[0].data = b"unreadable"
    assert desk.view(ws)["quality_sensitivity"]["status"] == "unavailable"


def test_old_bundle_without_quality_columns_is_unavailable():
    from aquascope.studio import desk

    ws, payload = _workspace()
    payload["observations"].pop("quality")
    payload["observations"].pop("quality_raw")
    ws.artifacts = tables.tables_for("fit", "flood_frequency", payload, names=["series"])
    assert desk.view(ws)["quality_sensitivity"]["status"] == "unavailable"


def test_bom_daily_last_value_keeps_the_same_readings_quality(monkeypatch):
    from aquascope.robustness import retained_quality

    readings = [
        StreamflowReading(
            source="bom",
            station_id="x",
            source_type="in_situ",
            reading_datetime=t,
            discharge_cms=value,
            quality=flag,
            quality_raw=flag,
        )
        for t, value, flag in [
            ("2020-01-01T00:30:00Z", 3, "suspect"),
            ("2020-01-01T02:30:00Z", 4, "provisional"),
            ("2020-01-02T00:30:00Z", 9, "suspect"),
        ]
    ]

    class Collector:
        def collect(self, **kwargs):
            return readings

    monkeypatch.setattr(explore, "build_collector", lambda *a, **k: Collector())
    result = explore.fetch_series("bom", "x", prefer_archive=False, variable="discharge", period_start="2020-01-01")
    assert result["series"].tolist() == [4, 9]
    assert retained_quality(result["series"])["quality"] == ["provisional", "suspect"]


def test_archive_reader_preserves_existing_quality_columns_and_old_files():
    import gzip

    from aquascope.archive.observations import read_csv_gz
    from aquascope.robustness import retained_quality

    raw = b'date,value,quality,quality_raw\n2020-01-01,4,suspect,"Ice, revised"\n'
    values = read_csv_gz(gzip.compress(raw))
    assert retained_quality(values) == {"quality": ["suspect"], "quality_raw": ["Ice, revised"]}
    old = read_csv_gz(gzip.compress(b"date,value\n2020-01-01,4\n"))
    assert retained_quality(old) == {} and old.tolist() == [4]


def test_archive_preserves_na_like_flag_text_without_changing_numeric_missing_values():
    import gzip
    import math

    from aquascope.archive.observations import read_csv_gz
    from aquascope.robustness import retained_quality

    raw = b"date,value,quality,quality_raw\n2020-01-01,NA,suspect,NA\n2020-01-02,4,approved,NULL\n2020-01-03,5,,\n"
    values, flags = read_csv_gz(gzip.compress(raw), include_quality=True)
    assert math.isnan(values.iloc[0]) and values.iloc[1:].tolist() == [4, 5]
    assert flags.tolist() == ["suspect", "approved", "unknown"]
    assert retained_quality(values)["quality_raw"] == ["NA", "NULL", None]


def test_one_suspect_subdaily_reading_excludes_the_whole_explicit_utc_day():
    from aquascope.robustness import flood_quality_sensitivity, retain_quality

    values, flags = _record()
    extra = pd.Series([900.0], index=pd.to_datetime(["2010-04-01T12:00:00"]))
    values = pd.concat([values, extra]).sort_index()
    codes = ["suspect" if t == extra.index[0] else "approved" for t in values.index]
    retain_quality(values, values.index, codes)
    result = flood_quality_sensitivity(values, return_period=25, estimator="gev_lmoments")
    assert result["status"] == "available"
    assert result["excluded_days"] == 1 and result["excluded_observations"] == 2


def test_revision_keeps_quality_metadata_aligned_to_the_capped_stored_record():
    from aquascope.studio import desk

    ws, _ = _workspace()
    result = desk.stored_record_tools(ws)["analyze_station"]("usgs", "x", years=2)
    obs = result["observations"]
    assert len(obs["t"]) == len(obs["quality"]) == len(obs["quality_raw"])
    flagged = obs["t"].index("2010-04-01T00:00:00")
    assert obs["quality"][flagged] == "suspect" and obs["quality_raw"][flagged] == "Ice affected"


@pytest.mark.parametrize("raw", ["NA", "NULL", "Ice, revised\nagency note"])
def test_raw_flag_text_survives_csv_and_stored_record_round_trip(raw):
    from aquascope.robustness import retained_quality
    from aquascope.studio import desk

    ws, payload = _workspace()
    payload["observations"]["quality_raw"][0] = raw
    ws.artifacts = tables.tables_for("fit", "flood_frequency", payload, names=["series"])
    record, _ = desk._stored_series(ws, "usgs", "x", step_id="fit")
    assert retained_quality(record)["quality_raw"][0] == raw


def test_desk_requires_the_reports_numeric_snapshot_before_comparing_flags():
    from aquascope.studio import desk

    ws, payload = _workspace()
    payload.pop("data_snapshot")
    result = desk.quality_sensitivity(ws)
    assert result["status"] == "unavailable" and "snapshot" in result["reason"]
