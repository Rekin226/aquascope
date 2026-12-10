"""Offline pairing statistics, with explicit Reach identity, units and quality policy."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aquascope.swot_flow import compare_stage_flow

SWORD = "57203000041"


def row(time, level, flag=0, unit="m"):
    return {"time": time, "wse": level, "quality_flag": flag, "units": {"wse": unit}}


def response(rows, **changes):
    return {
        "feature": "Reach",
        "feature_id": SWORD,
        "url": "https://example.test/hydrocron",
        "observations": rows,
        **changes,
    }


def compare(rows, values=(10.0, 20.0, 40.0), *, index=None, **kwargs):
    series = pd.Series(
        values, index=pd.to_datetime(index or ["2024-01-01", "2024-01-02", "2024-01-03"], format="mixed")
    )
    return compare_stage_flow(response(rows), series, flow_unit="m3/s", min_pairs=3, **kwargs)


def points():
    return [row("2024-01-01T03:00:00Z", -3), row("2024-01-02T03:00:00Z", -2), row("2024-01-03T03:00:00Z", 0)]


def test_signed_pearson_matches_independent_centred_dot_product():
    rows = points()
    for values, expected in [((10.0, 20.0, 40.0), 1.0), ((40.0, 30.0, 10.0), -1.0)]:
        result = compare(rows, values)
        assert result["status"] == "ok"
        assert result["pearson_r"] == pytest.approx(expected)
        x, y = np.array([-3.0, -2.0, 0.0]), np.array(values)
        x, y = x - x.mean(), y - y.mean()
        assert result["pearson_r"] == pytest.approx(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
        assert result["first_date"] == "2024-01-01" and result["last_date"] == "2024-01-03"
        assert result["units"] == {"wse": "m", "flow": "m3/s"}
        assert result["sword_id"] == SWORD
        json.dumps(result, allow_nan=False)


def test_utc_days_and_multiple_passes_are_one_pair_with_raw_flags():
    rows = [row("2024-01-02T01:00:00+02:00", -5, "0"), *points()]
    result = compare(rows)
    assert result["n_pairs"] == 3 and result["selected_passes"] == 4
    assert result["pairs"][0]["wse_m"] == -4
    assert [p["quality_flag"] for p in result["pairs"][0]["passes"]] == [0, "0"]
    assert result["selected_quality_counts"] == {"0": 4}


def test_missing_dates_are_not_filled_or_paired_by_position():
    result = compare(points(), index=["2023-12-31", "2024-01-01", "2024-01-03"])
    assert result["status"] == "insufficient_pairs" and result["n_pairs"] == 2
    assert [p["flow_m3_s"] for p in result["pairs"]] == [20, 40]


def test_quality_default_and_explicit_selection_never_interpret_lake_or_bad_flags():
    rows = points()
    rows[1]["quality_flag"] = 1
    rows[2]["quality_flag"] = "2"
    rows += [row("2024-01-02T08:00:00Z", 999, 3), row("2024-01-01T04:00:00Z", 123, None)]
    default = compare(rows)
    assert default["n_pairs"] == 1 and default["quality_flags"] == [0]
    assert default["quality_counts"] == {"0": 1, "1": 1, "2": 1, "3": 1, "None": 1}
    selected = compare(rows, quality_flags=(0, 1, 2))
    assert selected["n_pairs"] == 3 and selected["selected_passes"] == 3
    with pytest.raises(ValueError, match="Reach"):
        compare_stage_flow(response(points(), feature="PriorLake"), pd.Series(dtype=float), flow_unit="m3/s")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -999999999999, None, True])
def test_invalid_stage_never_enters_statistics(bad):
    rows = points()
    rows[0]["wse"] = bad
    assert compare(rows)["n_pairs"] == 2


@pytest.mark.parametrize("values", [(np.inf, 20, 40), (-1, 20, 40), (np.nan, 20, 40)])
def test_missing_or_negative_flow_is_excluded(values):
    assert compare(points(), values)["n_pairs"] == 2


@pytest.mark.parametrize("values,rows", [((0, 0, 0), points()), ((10, 20, 40), [row(p["time"], 5) for p in points()])])
def test_constant_series_returns_no_nan(values, rows):
    result = compare(rows, values)
    assert result["status"] == "constant_series" and result["pearson_r"] is None
    json.dumps(result, allow_nan=False)


def test_window_excludes_outside_observations_before_day_aggregation():
    result = compare(points(), start_time="2024-01-02T03:00:00Z", end_time="2024-01-03T03:00:00Z")
    assert result["n_pairs"] == 2 and result["first_date"] == "2024-01-02"
    assert result["window"]["start"] == "2024-01-02T03:00:00+00:00"


def test_default_ten_day_policy_is_configurable():
    series = pd.Series([10, 20, 40], index=pd.date_range("2024-01-01", periods=3))
    default = compare_stage_flow(response(points()), series, flow_unit="m3/s")
    assert default["status"] == "insufficient_pairs" and default["min_pairs"] == 10
    assert compare_stage_flow(response(points()), series, flow_unit="m3/s", min_pairs=3)["status"] == "ok"


@pytest.mark.parametrize(
    "kwargs",
    [{"min_pairs": 2}, {"min_pairs": True}, {"quality_flags": (3,)}, {"quality_flags": ()}, {"flow_unit": "cfs"}],
)
def test_policy_and_flow_units_are_validated(kwargs):
    series = pd.Series([1, 2, 3], index=pd.date_range("2024-01-01", periods=3))
    with pytest.raises(ValueError):
        compare_stage_flow(response(points()), series, **{"flow_unit": "m3/s", **kwargs})


def test_selected_elevation_units_and_duplicate_model_dates_are_rejected():
    with pytest.raises(ValueError, match="metres"):
        compare([row(p["time"], p["wse"], unit="ft") for p in points()])
    with pytest.raises(ValueError, match="one valid"):
        compare(points(), index=["2024-01-01", "2024-01-01T12:00:00", "2024-01-03"])
