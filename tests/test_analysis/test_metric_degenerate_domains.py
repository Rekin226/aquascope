"""Constant score domains stay undefined after floating-point means and masking."""

import math

import numpy as np
import pandas as pd
import pytest

from aquascope.analysis import metrics
from aquascope.models.rainfall_runoff import GR5J, GR6J, calibrate

SCORES = [metrics.nse, metrics.r2, metrics.log_nse, metrics.kge]


@pytest.mark.parametrize("score", SCORES, ids=lambda score: score.__name__)
@pytest.mark.parametrize("value", [0.0, 0.1, 3.14])
def test_constant_observations_cannot_manufacture_perfect_skill(score, value):
    observed = np.full(39, value)
    assert math.isnan(score(observed, observed.copy()))


@pytest.mark.parametrize("value", [0.1, 3.14, 5.5])
def test_kge_is_undefined_for_a_constant_simulation_without_division_warnings(value):
    observed = np.linspace(1.0, 10.0, 39)
    simulated = np.full(39, value)
    with np.errstate(divide="raise", invalid="raise"):
        assert math.isnan(metrics.kge(observed, simulated))


def test_variable_flows_that_collapse_under_log_epsilon_have_no_log_nse():
    observed = np.linspace(1e-300, 2e-300, 39)
    assert np.unique(observed).size == 39
    assert np.unique(np.log(observed + 1e-6)).size == 1
    assert math.isnan(metrics.log_nse(observed, 2 * observed))
    assert metrics.pbias(observed, 2 * observed) == pytest.approx(100.0)


@pytest.mark.parametrize("score", SCORES, ids=lambda score: score.__name__)
def test_degeneracy_is_checked_on_the_remaining_finite_pairs(score):
    # The apparently variable observation is paired with missing simulation.
    observed = np.r_[np.full(39, 0.1), 2.0, np.nan, np.inf]
    simulated = np.r_[np.full(39, 0.1), np.nan, 3.0, 4.0]
    assert math.isnan(score(observed, simulated))


@pytest.mark.parametrize("score", SCORES, ids=lambda score: score.__name__)
def test_normal_finite_pairing_keeps_the_clean_record_score(score):
    observed = np.array([1.0, np.nan, 2.0, 3.0, np.inf, 4.0])
    simulated = np.array([1.0, 7.0, 2.2, 2.8, 8.0, 4.3])
    expected = score(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.2, 2.8, 4.3]))
    assert math.isfinite(expected)
    assert score(observed, simulated) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("score", SCORES, ids=lambda score: score.__name__)
def test_small_but_resolved_variation_is_not_mistaken_for_a_constant(score):
    observed = 0.1 + np.arange(39) * 1e-10
    assert np.unique(observed).size == 39
    assert score(observed, observed.copy()) == pytest.approx(1.0)


def test_nse_still_accepts_the_constant_mean_prediction_for_variable_observations():
    observed = np.linspace(1.0, 10.0, 39)
    assert metrics.nse(observed, np.full_like(observed, observed.mean())) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("name", ["gr5j", "gr6j"])
def test_real_calibration_rejects_the_collapsed_log_score_domain(name):
    dates = pd.date_range("2024-01-01", periods=39, freq="D")
    precip = pd.Series(np.resize([20.0, 2.0, 0.0, 0.0, 5.0], len(dates)), index=dates)
    pet = pd.Series(1.0, index=dates)
    observed = pd.Series(np.linspace(1e-300, 2e-300, len(dates)), index=dates)
    values = [250.0, 0.6, 75.0, 2.0, 0.3] + ([4.0] if name == "gr6j" else [])
    model = {"gr5j": GR5J, "gr6j": GR6J}[name](*values)
    with pytest.raises(ValueError, match="Cannot evaluate log_nse"):
        calibrate(
            precip,
            pet,
            observed,
            objective="log_nse",
            warmup_days=0,
            param_bounds={key: (value, value) for key, value in model.params.items()},
            seed=42,
            maxiter=1,
            model=name,
        )
