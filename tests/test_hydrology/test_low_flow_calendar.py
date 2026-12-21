"""Low-flow windows represent consecutive calendar days, including missing days."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aquascope.hydrology import low_flow_stat


def _daily_with_gaps(end_year: int = 2002) -> pd.Series:
    q = pd.Series(10.0, index=pd.date_range("2000-01-01", f"{end_year}-12-31", freq="D"))
    for year in range(2000, end_year + 1):
        q.loc[f"{year}-01-01" : f"{year}-01-03"] = 0.0
        q.loc[f"{year}-01-04"] = np.nan
        q.loc[f"{year}-01-05" : f"{year}-01-08"] = 0.0
    return q


@pytest.mark.parametrize("n_day", [7, 30])
def test_missing_dates_and_explicit_nan_break_the_same_n_day_windows(n_day):
    q = _daily_with_gaps()
    # Four valid zero days plus three normal days is the lowest complete window.
    # The seven zero observations span eight days and cannot form a 7-day mean.
    expected = (n_day - 4) * 10.0 / n_day
    assert low_flow_stat(q, n_day=n_day) == pytest.approx(expected)
    assert low_flow_stat(q.dropna(), n_day=n_day) == pytest.approx(expected)


def test_incomplete_windows_do_not_count_as_n_day_averages():
    # There are three calendar years, but never seven consecutive observations.
    q = pd.Series(2.0, index=pd.date_range("2000-01-01", "2002-12-31", freq="2D"))
    with pytest.raises(ValueError, match="≥3"):
        low_flow_stat(q)


def test_missing_day_at_year_boundary_breaks_the_window():
    q = pd.Series(10.0, index=pd.date_range("1999-12-01", "2003-12-31", freq="D"))
    for year in range(2000, 2004):
        q.loc[f"{year - 1}-12-28" : f"{year - 1}-12-30"] = 0.0
        q.loc[f"{year - 1}-12-31"] = np.nan
        q.loc[f"{year}-01-01" : f"{year}-01-04"] = 0.0
    assert low_flow_stat(q.dropna()) == pytest.approx(low_flow_stat(q))
    assert low_flow_stat(q.dropna()) > 0


@pytest.mark.parametrize("timezone", [None, "America/New_York", "America/Sao_Paulo"])
def test_daily_local_dates_keep_complete_window_results_across_dst(timezone):
    # Noon remains a valid local time even in zones with midnight DST transitions.
    dates = pd.date_range("2017-01-01 12:00", "2019-12-31 12:00", freq="D", tz=timezone)
    q = pd.Series(2.0 + np.sin(np.arange(len(dates)) / 20), index=dates)
    annual = q.rolling(7, min_periods=7).mean().resample("YS").min().dropna()
    expected = float(np.interp(0.1, np.arange(1, len(annual) + 1) / (len(annual) + 1), np.sort(annual)))
    assert low_flow_stat(q) == expected


@pytest.mark.parametrize("same_day_offset", [pd.Timedelta(0), pd.Timedelta(hours=1)])
def test_duplicate_calendar_days_are_rejected(same_day_offset):
    q = _daily_with_gaps()
    duplicate = pd.Series([0.0], index=[q.index[0] + same_day_offset])
    with pytest.raises(ValueError, match="one observation per calendar day"):
        low_flow_stat(pd.concat([q, duplicate]).sort_index())


def test_missing_timestamps_are_rejected():
    q = _daily_with_gaps()
    q.index = pd.DatetimeIndex([pd.NaT, *q.index[1:]])
    with pytest.raises(ValueError, match="missing dates"):
        low_flow_stat(q)


def test_non_datetime_index_is_rejected():
    q = pd.Series(np.ones(1096))
    with pytest.raises(ValueError, match="DatetimeIndex"):
        low_flow_stat(q)


def test_input_order_does_not_change_calendar_windows_or_mutate_input():
    q = _daily_with_gaps().dropna().iloc[::-1]
    original = q.copy()
    assert low_flow_stat(q) == pytest.approx(30.0 / 7)
    pd.testing.assert_series_equal(q, original)


def test_public_low_flow_context_preserves_missing_day_boundaries(monkeypatch):
    from aquascope import problems

    q = _daily_with_gaps(2009)

    def fake_fetch(*args, **kwargs):
        return {"series": q, "variable": "discharge", "unit": "m3/s", "note": "synthetic", "requested": {}}

    monkeypatch.setattr(problems, "fetch_series", fake_fetch)
    result = problems.low_flow_context("usgs", "synthetic")
    assert result["low_flow"]["7q10"] == pytest.approx(30.0 / 7)
