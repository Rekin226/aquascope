"""Annual maxima are grouped by water year (October to September), not calendar year."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from aquascope.hydrology.flood_frequency import _extract_annual_max, fit_gev, fit_lp3

# USGS 03183500, Greenbrier River at Alderson, WV: 1985-05-24 is water year 1985, 1985-11-05 is water year 1986.
GREENBRIER = pd.Series(
    [38700.0, 20700.0, 90600.0, 33800.0, 25900.0, 38500.0],
    index=pd.to_datetime(["1984-02-15", "1985-05-24", "1985-11-05", "1987-04-16", "1988-01-20", "1989-04-26"]),
)


def _daily(start: str, end: str) -> pd.Series:
    idx = pd.date_range(start, end, freq="D")
    return pd.Series(np.random.default_rng(0).gamma(2.0, 10.0, len(idx)), index=idx)


def test_dated_peaks_keep_both_floods_of_a_calendar_year():
    am = _extract_annual_max(GREENBRIER)
    assert list(am.index.year) == [1984, 1985, 1986, 1987, 1988, 1989]
    assert list(am) == list(GREENBRIER)


@pytest.mark.parametrize(("fit", "ci_level"), [(fit_gev, None), (fit_lp3, 0.90)])
def test_fits_use_every_dated_peak(fit, ci_level):
    assert len(fit(GREENBRIER, return_periods=[10], ci_level=ci_level).annual_max) == len(GREENBRIER)


def test_october_starts_the_next_water_year():
    q = pd.Series([5.0, 7.0], index=pd.to_datetime(["2019-09-30", "2020-10-01"]))
    assert _extract_annual_max(q).to_dict() == {pd.Timestamp("2019-01-01"): 5.0, pd.Timestamp("2021-01-01"): 7.0}


def test_maxima_labelled_by_year_pass_through_unchanged():
    """Callers such as the Explorer pass maxima already labelled 1 January; those must not move or merge."""
    s = pd.Series(np.arange(10.0), index=pd.to_datetime([f"{y}-01-01" for y in range(1990, 2000)]))
    pd.testing.assert_series_equal(_extract_annual_max(s), s, check_freq=False, check_index_type=False)


def test_daily_record_drops_partial_first_and_last_water_years():
    am = _extract_annual_max(_daily("2000-01-01", "2005-12-31"))
    assert list(am.index.year) == [2001, 2002, 2003, 2004, 2005]


def test_daily_record_of_whole_water_years_keeps_them_all():
    am = _extract_annual_max(_daily("1999-10-01", "2005-09-30"))
    assert list(am.index.year) == [2000, 2001, 2002, 2003, 2004, 2005]


def test_calendar_year_is_still_available():
    q = _daily("2000-01-01", "2005-12-31")
    expected = q.groupby(q.index.year).max()
    am = _extract_annual_max(q, year_start_month=1)
    assert list(am.index.year) == list(expected.index)
    assert list(am) == list(expected)


def test_timezone_is_kept():
    am = _extract_annual_max(GREENBRIER.tz_localize("UTC"))
    assert str(am.index.tz) == "UTC"
    assert len(am) == len(GREENBRIER)


def test_dropped_annual_peaks_are_reported(caplog):
    with caplog.at_level(logging.WARNING, logger="aquascope.hydrology.flood_frequency"):
        _extract_annual_max(GREENBRIER, year_start_month=1)
    assert "1 of 6 annual peaks" in caplog.text


@pytest.mark.parametrize("month", [0, 13])
def test_bad_start_month_is_refused(month):
    with pytest.raises(ValueError, match="year_start_month"):
        _extract_annual_max(GREENBRIER, year_start_month=month)


def test_undated_series_is_refused():
    with pytest.raises(TypeError, match="DatetimeIndex"):
        _extract_annual_max(pd.Series([1.0, 2.0, 3.0]))
