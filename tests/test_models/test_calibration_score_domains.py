"""Calibration rejects undefined objectives before returning fitted parameters."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aquascope.models import rainfall_runoff as models
from aquascope.models.cemaneige import CemaNeige

CASES = [(name, mode) for name in ["gr4j", "gr5j", "gr6j"] for mode in ["rain", "cemaneige"]]
CASES.append(("gr4j", "snow"))


def _case(name="gr4j", mode="rain"):
    index = pd.date_range("2020-01-01", periods=39)
    precip = pd.Series(np.resize([6.0, 0.0, 2.0], len(index)), index=index)
    pet = pd.Series(0.5, index=index)
    temperature = pd.Series(np.resize([-3.0, 2.0, 5.0], len(index)), index=index)
    values = [250.0, 0.6, 75.0, 2.0] + ([0.3] if name != "gr4j" else [])
    if name == "gr6j":
        values.append(4.0)
    rainfall_model = {"gr4j": models.GR4J, "gr5j": models.GR5J, "gr6j": models.GR6J}[name](*values)
    params = rainfall_model.params
    snow = CemaNeige(precip, temperature)
    liquid = precip
    if mode == "cemaneige":
        params.update(CTG=0.4, Kf=3.0)
        liquid = snow.simulate(ctg=0.4, kf=3.0).liquid
    elif mode == "snow":
        liquid = models.degree_day_snow(precip, temperature)
    observed = rainfall_model.simulate(liquid, pet).streamflow

    def fit(observations, **overrides):
        options = dict(warmup_days=0, maxiter=0, seed=42)
        options.update(overrides)
        if mode == "snow":
            return models.calibrate_snow(precip, pet, temperature, observations, **options)
        return models.calibrate(
            snow if mode == "cemaneige" else precip,
            pet,
            observations,
            model=name,
            param_bounds={key: (value, value) for key, value in params.items()},
            **options,
        )

    return observed, fit


@pytest.mark.parametrize("name,mode", CASES)
@pytest.mark.parametrize("domain", ["constant", "constant_log"])
def test_undefined_domain_is_rejected_before_optimizer(monkeypatch, name, mode, domain):
    observed, fit = _case(name, mode)
    observed[:] = 0.1 if domain == "constant" else np.linspace(1e-300, 2e-300, len(observed))

    def forbidden(*args, **kwargs):
        pytest.fail("An undefined calibration objective reached the optimizer")

    monkeypatch.setattr("scipy.optimize.differential_evolution", forbidden)
    with pytest.raises(ValueError, match="Cannot evaluate"):
        fit(observed, objective="nse" if domain == "constant" else "log_nse")


@pytest.mark.parametrize("name,mode", CASES)
@pytest.mark.parametrize("dtype", ["object", "Float64"])
def test_nullable_observations_match_numeric_missing_values(name, mode, dtype):
    observed, fit = _case(name, mode)
    observed.iloc[8] = np.nan
    expected = fit(observed, objective="nse")
    nullable = observed.astype(dtype)
    nullable.iloc[8] = pd.NA
    result = fit(nullable, objective="nse")
    assert result.params == expected.params
    assert result.objective_value == expected.objective_value
    pd.testing.assert_series_equal(result.simulated, expected.simulated)


@pytest.mark.parametrize("name", ["gr4j", "gr5j", "gr6j"])
@pytest.mark.parametrize("objective", ["nse", "kge", "log_nse"])
def test_defined_domain_can_be_fitted_and_replayed(name, objective):
    observed, fit = _case(name)
    result = fit(observed, objective=objective)
    assert result.objective_value == pytest.approx(1.0)
    pd.testing.assert_series_equal(result.simulated, observed)


@pytest.mark.parametrize("name,mode", CASES)
def test_undefined_fitted_score_cannot_be_returned(monkeypatch, name, mode):
    observed, fit = _case(name, mode)

    class ConstantSimulation:
        def __init__(self, *args, **kwargs):
            pass

        def simulate(self, precip, pet, **kwargs):
            return SimpleNamespace(streamflow=pd.Series(0.1, index=precip.index))

    def fake_optimizer(fn, bounds, **options):
        return SimpleNamespace(x=np.array([low for low, high in bounds]), fun=1e6, nit=0)

    monkeypatch.setattr(models, name.upper(), ConstantSimulation)
    monkeypatch.setattr("scipy.optimize.differential_evolution", fake_optimizer)
    with pytest.raises(ValueError, match="No finite kge score"):
        fit(observed, objective="kge")


@pytest.mark.parametrize("name,mode", CASES)
@pytest.mark.parametrize("warmup", [True, -1, 39])
def test_invalid_warmup_is_rejected_before_optimizer(monkeypatch, name, mode, warmup):
    observed, fit = _case(name, mode)

    def forbidden(*args, **kwargs):
        pytest.fail("An invalid warm-up reached the optimizer")

    monkeypatch.setattr("scipy.optimize.differential_evolution", forbidden)
    with pytest.raises(ValueError, match="warm-up"):
        fit(observed, warmup_days=warmup)


def test_degree_day_snow_penalizes_infinite_scores(monkeypatch):
    observed, fit = _case(mode="snow")

    def score(obs, sim):
        return 1.0 if np.array_equal(obs, sim) else np.inf

    def optimizer(fn, bounds, **options):
        values = np.array([low for low, high in bounds])
        penalty = fn(values)
        assert penalty == 1e6
        return SimpleNamespace(x=values, fun=penalty, nit=0)

    monkeypatch.setattr("aquascope.analysis.metrics.nse", score)
    monkeypatch.setattr("scipy.optimize.differential_evolution", optimizer)
    with pytest.raises(ValueError, match="No finite nse score"):
        fit(observed, objective="nse")


@pytest.mark.parametrize("warmup", [True, -1, 3])
def test_cemaneige_date_mismatch_precedes_invalid_warmup(warmup):
    dates = pd.date_range("2020-01-01", periods=3)
    precip = pd.Series(5.0, index=dates)
    pet = pd.Series(1.0, index=dates)
    snow = CemaNeige(precip, pd.Series(2.0, index=dates))
    observed = pd.Series([1.0, 2.0, 3.0], index=dates + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="same dates"):
        models.calibrate(snow, pet, observed, warmup_days=warmup, maxiter=0)
