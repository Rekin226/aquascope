"""GR-family calibration uses real optimizations and reproducible model output."""

import numpy as np
import pandas as pd
import pytest

from aquascope.analysis import metrics
from aquascope.models.cemaneige import CemaNeige
from aquascope.models.rainfall_runoff import GR4J, GR5J, GR6J, calibrate


def _forcing(days: int = 72) -> tuple[pd.Series, pd.Series]:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rainfall = np.random.default_rng(103).gamma(1.3, 10.0, days)
    rainfall[np.arange(days) % 5 > 2] = 0.0
    return pd.Series(rainfall, index=dates), pd.Series(1.5, index=dates)


def _model(name: str) -> GR5J | GR6J:
    if name == "gr5j":
        return GR5J(280.0, 1.4, 85.0, 2.2, 0.35)
    return GR6J(280.0, 1.4, 85.0, 2.2, -0.25, 4.5)


def _fixed(params: dict[str, float]) -> dict[str, tuple[float, float]]:
    return {key: (value, value) for key, value in params.items()}


@pytest.mark.parametrize(
    "name,objective",
    [("gr5j", "nse"), ("gr6j", "kge"), ("gr6j", "log_nse")],
)
def test_recovers_parameter_after_warmup_and_missing_observations(name: str, objective: str) -> None:
    precip, pet = _forcing()
    true_model = _model(name)
    observed = true_model.simulate(precip, pet).streamflow.copy()
    warmup = 16
    # These values must be excluded from scoring, while their forcing still
    # initializes the stores used in the evaluation period.
    observed.iloc[:warmup] = 1e6
    observed.iloc[[22, 40, 58]] = np.nan
    bounds = _fixed(true_model.params)
    bounds["X5"] = (0.15, 0.65) if name == "gr5j" else (-0.6, 0.2)

    result = calibrate(
        precip,
        pet,
        observed,
        model=name,
        objective=objective,
        warmup_days=warmup,
        param_bounds=bounds,
        seed=17,
        maxiter=8,
    )

    assert result.objective_name == objective
    assert result.objective_value > 0.999
    assert result.params["X5"] == pytest.approx(true_model.params["X5"], abs=1e-3)
    assert set(result.params) == set(true_model.params)
    for key, value in true_model.params.items():
        if key != "X5":
            assert result.params[key] == pytest.approx(value, abs=1e-10)
    assert result.simulated.index.equals(precip.index)
    assert len(result.simulated) == len(precip)
    assert np.isfinite(result.simulated).all()
    assert result.n_iterations > 0

    # Returned parameters must be physical values, usable directly by the model.
    replay = type(true_model)(**{key.lower(): value for key, value in result.params.items()})
    pd.testing.assert_series_equal(result.simulated, replay.simulate(precip, pet).streamflow)
    score = getattr(metrics, objective)(observed.iloc[warmup:].to_numpy(), result.simulated.iloc[warmup:].to_numpy())
    assert result.objective_value == pytest.approx(score, abs=1e-12)


@pytest.mark.parametrize("name", ["gr5j", "gr6j"])
def test_cemaneige_parameters_follow_every_rainfall_runoff_parameter(name: str) -> None:
    precip, pet = _forcing(days=65)
    temperature = pd.Series(8 * np.sin(np.arange(len(precip)) * 0.3), index=precip.index)
    snow = CemaNeige(precip, temperature)
    true_model = _model(name)
    ctg, kf = 0.73, 3.7
    liquid = snow.simulate(ctg=ctg, kf=kf).liquid
    observed = true_model.simulate(liquid, pet).streamflow

    result = calibrate(
        snow,
        pet,
        observed,
        model=name,
        objective="nse",
        warmup_days=5,
        param_bounds={**_fixed(true_model.params), "CTG": (ctg, ctg), "Kf": (2.5, 5.0)},
        seed=9,
        maxiter=6,
    )

    assert set(result.params) == {*true_model.params, "CTG", "Kf"}
    assert result.params["CTG"] == ctg
    assert result.params["Kf"] == pytest.approx(kf, abs=0.01)
    assert result.objective_value > 0.9999
    for key, value in true_model.params.items():
        assert result.params[key] == pytest.approx(value, abs=1e-10)
    fitted_model = type(true_model)(**{key.lower(): result.params[key] for key in true_model.params})
    replay = fitted_model.simulate(
        snow.simulate(ctg=result.params["CTG"], kf=result.params["Kf"]).liquid, pet
    ).streamflow
    pd.testing.assert_series_equal(result.simulated, replay)


def test_default_model_is_exactly_the_explicit_gr4j_path() -> None:
    precip, pet = _forcing(days=40)
    model = GR4J(320, 0.6, 100, 2)
    observed = model.simulate(precip, pet).streamflow
    options = dict(
        param_bounds={**_fixed(model.params), "X2": (0.2, 1.0)},
        objective="nse",
        warmup_days=5,
        seed=31,
        maxiter=2,
    )
    default = calibrate(precip, pet, observed, **options)
    explicit = calibrate(precip, pet, observed, model="gr4j", **options)
    assert default.params == explicit.params
    assert default.objective_value == explicit.objective_value
    assert default.n_iterations == explicit.n_iterations
    pd.testing.assert_series_equal(default.simulated, explicit.simulated)


def test_rejects_unknown_model() -> None:
    precip, pet = _forcing(days=8)
    with pytest.raises(ValueError, match="(?i)model|gr4j|gr5j|gr6j"):
        calibrate(precip, pet, precip, model="gr7j", warmup_days=0, maxiter=0)


@pytest.mark.parametrize("name", ["gr5j", "gr6j"])
@pytest.mark.parametrize("dtype", ["object", "Float64"])
@pytest.mark.parametrize("with_snow", [False, True])
def test_nullable_missing_observations_are_scored_as_missing(name: str, dtype: str, with_snow: bool) -> None:
    precip, pet = _forcing(days=12)
    true_model = _model(name)
    bounds = _fixed(true_model.params)
    if with_snow:
        temperature = pd.Series(np.linspace(-5, 10, len(precip)), index=precip.index)
        snow = CemaNeige(precip, temperature)
        liquid = snow.simulate(ctg=0.73, kf=3.7).liquid
        observed = true_model.simulate(liquid, pet).streamflow.astype(dtype)
        forcing = snow
        bounds.update({"CTG": (0.73, 0.73), "Kf": (3.7, 3.7)})
    else:
        observed = true_model.simulate(precip, pet).streamflow.astype(dtype)
        forcing = precip
    observed.iloc[3] = pd.NA
    result = calibrate(
        forcing,
        pet,
        observed,
        model=name,
        warmup_days=1,
        param_bounds=bounds,
        maxiter=0,
    )
    assert result.objective_value == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["gr5j", "gr6j"])
@pytest.mark.parametrize("objective", ["nse", "kge", "log_nse"])
def test_undefined_observation_metric_is_rejected(name: str, objective: str) -> None:
    precip, pet = _forcing(days=12)
    observed = pd.Series(1.0, index=precip.index)
    with pytest.raises(ValueError, match="Cannot evaluate"):
        calibrate(precip, pet, observed, model=name, objective=objective, warmup_days=1, maxiter=0)


@pytest.mark.parametrize(
    "name,bounds",
    [
        ("gr5j", {"X1": (0, 100)}),
        ("gr6j", {"X6": (0, 10)}),
        ("gr5j", {"X4": (-1, 2)}),
        ("gr6j", {"X3": (200, 50)}),
        ("gr5j", {"X2": (np.nan, 1)}),
        ("gr6j", {"X5": (0, np.inf)}),
        ("gr5j", {"X7": (1, 2)}),
    ],
)
def test_rejects_invalid_new_model_bounds(name: str, bounds: dict[str, tuple[float, float]]) -> None:
    precip, pet = _forcing(days=8)
    with pytest.raises(ValueError):
        calibrate(precip, pet, precip, model=name, param_bounds=bounds, warmup_days=0, maxiter=0)


@pytest.mark.parametrize("name", ["gr5j", "gr6j"])
@pytest.mark.parametrize("bad", ["pet_dates", "observation_dates", "gap", "negative", "warmup", "no_observations"])
def test_rejects_invalid_calibration_inputs(name: str, bad: str) -> None:
    precip, pet = _forcing(days=8)
    model = _model(name)
    observed = model.simulate(precip, pet).streamflow
    warmup = 1
    if bad == "pet_dates":
        pet = pet.shift(freq="D")
    elif bad == "observation_dates":
        observed = observed.shift(freq="D")
    elif bad == "gap":
        precip, pet, observed = (series.drop(precip.index[2]) for series in (precip, pet, observed))
    elif bad == "negative":
        precip.iloc[2] = -1
    elif bad == "warmup":
        warmup = len(precip)
    else:
        observed.iloc[warmup:] = np.nan
    with pytest.raises(ValueError):
        calibrate(
            precip,
            pet,
            observed,
            model=name,
            warmup_days=warmup,
            param_bounds=_fixed(model.params),
            maxiter=0,
        )
