"""Recent gauge flow uses calendar days without borrowing older observations."""

import json

import numpy as np
import pandas as pd
import pytest

from aquascope import problems


def _record(days: int, observed_days: int, *, explicit_missing: bool = False) -> pd.Series:
    dates = pd.date_range(end="2026-08-31", periods=days, freq="D")
    history = pd.Series(100.0, index=pd.date_range(end=dates[0] - pd.Timedelta(days=1), periods=180))
    recent = pd.Series(np.nan, index=dates)
    recent.iloc[: observed_days - 1] = 1.0
    recent.iloc[-1] = 1.0
    record = pd.concat([history, recent])
    return record if explicit_missing else record.dropna()


@pytest.mark.parametrize("days", [30, 90])
@pytest.mark.parametrize("explicit_missing", [False, True])
def test_recent_window_does_not_fill_missing_days_with_older_flows(days, explicit_missing):
    record = _record(days, days // 2, explicit_missing=explicit_missing)

    result = problems._flow_context(record, years=1)

    assert f"last_{days}d_mean" not in result["recent"]
    assert f"last_{days}d_exceedance_pct" not in result["recent"]
    assert result["recent"]["end"] == "2026-08-31"


@pytest.mark.parametrize("days", [30, 90])
@pytest.mark.parametrize("missing_days", [0, 1])
def test_recent_window_requires_eighty_percent_observed_calendar_days(days, missing_days):
    observed_days = days * 4 // 5 - missing_days
    record = _record(days, observed_days)

    result = problems._flow_context(record, years=1)

    if missing_days:
        assert f"last_{days}d_mean" not in result["recent"]
        assert f"last_{days}d_exceedance_pct" not in result["recent"]
    else:
        assert result["recent"][f"last_{days}d_mean"] == 1.0
        assert result["recent"][f"last_{days}d_exceedance_pct"] == pytest.approx(100.0 * 180 / (180 + observed_days))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("days", [30, 90])
def test_complete_calendar_window_keeps_its_inclusive_first_and_last_day(days):
    record = _record(days, days)
    record.loc[record.index[-days]] = 31.0

    recent = problems._flow_context(record, years=1)["recent"]

    assert recent[f"last_{days}d_mean"] == pytest.approx((days + 30.0) / days)


def test_recent_window_anchors_to_last_observation_not_trailing_missing_dates():
    record = _record(30, 24, explicit_missing=True)
    trailing = pd.Series(np.nan, index=pd.date_range("2026-09-01", periods=15))

    recent = problems._flow_context(pd.concat([record, trailing]), years=1)["recent"]

    assert recent["end"] == "2026-08-31"
    assert recent["last_30d_mean"] == 1.0


def test_recent_window_counts_daily_means_instead_of_subdaily_readings():
    dates = pd.date_range("2026-08-01", "2026-08-31", freq="h")
    sparse = pd.Series(1.0, index=dates[dates.day.isin([1, 2, 3, 31])])
    history = pd.Series(100.0, index=pd.date_range(end="2026-07-31", periods=180))

    recent = problems._flow_context(pd.concat([history, sparse]), years=1)["recent"]

    assert "last_30d_mean" not in recent


def test_calendar_window_spans_autumn_daylight_saving_change():
    dates = pd.date_range(end="2024-11-10", periods=100, freq="D", tz="Europe/Paris")
    record = pd.Series(100.0, index=dates)
    record.iloc[-30:] = 1.0
    record.iloc[-30] = 31.0

    recent = problems._flow_context(record, years=1)["recent"]

    assert recent["last_30d_mean"] == 2.0


def test_low_flow_context_does_not_publish_a_sparse_recent_window(monkeypatch):
    record = _record(30, 15)
    monkeypatch.setattr(
        problems,
        "fetch_series",
        lambda *args, **kwargs: {"series": record, "variable": "discharge", "unit": "m3/s", "note": "offline"},
    )

    result = problems.low_flow_context("uk_ea", "test-gauge")

    assert result["unit"] == "m3/s"
    assert result["recent"]["end"] == "2026-08-31"
    assert "last_30d_mean" not in result["recent"]
    assert "last_30d_exceedance_pct" not in result["recent"]
    json.dumps(result, allow_nan=False)
