"""Percentile labels must identify the empirical curve's one-based ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aquascope.hydrology import flow_duration_curve


@pytest.mark.parametrize("percentile, expected", [(5, 20), (25, 16), (50, 11), (95, 2), (100, 1)])
def test_percentiles_match_exact_exceedance_points(percentile, expected):
    flow = pd.Series(np.arange(1.0, 21.0))
    result = flow_duration_curve(flow, percentiles=[percentile])

    assert result.percentiles[percentile] == expected
    point = np.flatnonzero(result.exceedance == percentile).item()
    assert result.percentiles[percentile] == result.discharge[point]


def test_q29_selects_the_exact_rank_but_not_the_next_float():
    above = np.nextafter(29.0, np.inf)
    result = flow_duration_curve(pd.Series(np.arange(1.0, 101.0)), percentiles=[29, above])

    assert result.percentiles == {29: 72, above: 71}
    assert result.exceedance[28] == 29


def test_percentiles_retain_stepwise_selection_between_points():
    result = flow_duration_curve(pd.Series(np.arange(1.0, 21.0)), percentiles=[0, 6, 99, 100])

    assert result.percentiles == {0: 20, 6: 19, 99: 1, 100: 1}


def test_repeated_discharge_and_missing_observations_keep_empirical_ranks():
    result = flow_duration_curve(pd.Series([8.0, np.nan, 8.0, 4.0, 2.0]), percentiles=[50, 75])

    assert result.percentiles == {50: 8, 75: 4}
    np.testing.assert_array_equal(result.exceedance, [25, 50, 75, 100])


def test_workbench_reports_the_same_percentiles_as_its_curve():
    from aquascope.workbench import flow_duration

    frame = pd.DataFrame({"flow": np.arange(1.0, 21.0)})
    result = flow_duration(frame, column="flow")

    assert result["percentiles"]["50"] == 11
    assert result["percentiles"]["95"] == 2
