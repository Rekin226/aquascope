"""GR6J parity with the independent airGR core and daily water balance."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aquascope.models.rainfall_runoff import GR6J

REFERENCE = Path(__file__).resolve().parents[1] / "fixtures/gr6j/airgr-gr6j-1.7.9.csv"


@pytest.mark.parametrize("case", ["exchange_gain_and_loss", "exchange_off", "strong_loss", "fast_exponential_store"])
def test_matches_independent_airgr_trace(case: str) -> None:
    data = pd.read_csv(REFERENCE, parse_dates=["date"], index_col="date")
    data = data.loc[data["case"] == case]
    params = {f"x{i}": float(data[f"X{i}"].iloc[0]) for i in range(1, 7)}
    actual = GR6J(**params).simulate(data["precip_mm_day"], data["pet_mm_day"])

    for field, column in (
        ("streamflow", "Qsim_mm_day"),
        ("production_store", "Prod_mm"),
        ("routing_store", "Rout_mm"),
        ("exponential_store", "Exp_mm"),
        ("potential_exchange", "Exch_mm_day"),
        ("actual_exchange", "AExch_mm_day"),
    ):
        series = getattr(actual, field)
        assert series.index.equals(data.index)
        np.testing.assert_allclose(series, data[column], rtol=0, atol=1e-6)
    assert len(data) == 64
    assert (actual.streamflow >= 0).all()
    assert actual.params == {key.upper(): value for key, value in params.items()}
    if case == "exchange_gain_and_loss":
        assert (actual.potential_exchange > 0).any()
        assert (actual.potential_exchange < 0).any()
    if case == "exchange_off":
        assert (actual.actual_exchange == 0).all()
    if case == "strong_loss":
        assert (actual.exponential_store < -33 * params["x6"]).any()


@pytest.mark.parametrize("x2,x5", [(0, 0.6), (1.027, 0.6), (100, 1)])
def test_daily_water_balance_includes_all_three_exchanges(x2: float, x5: float) -> None:
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    precip = pd.Series(np.resize([60.0, 82.0, 48.0, 0.0, 0.0, 0.0, 0.0], 100), index=dates)
    pet = pd.Series(0.0, index=dates)
    # X4=.5 empties both unit hydrographs within each day, and PET=0 removes
    # evapotranspiration. The balance is then observable from the three stores.
    result = GR6J(200, x2, 80, 0.5, x5, 4.5).simulate(precip, pet)
    stored = result.production_store + result.routing_store + result.exponential_store
    initial = 0.3 * 200 + 0.5 * 80
    change = stored.diff()
    change.iloc[0] = stored.iloc[0] - initial
    np.testing.assert_allclose(change, precip + result.actual_exchange - result.streamflow, rtol=0, atol=1e-10)


@pytest.mark.parametrize("bad", ["offset", "gap", "missing", "negative", "infinite", "empty"])
def test_rejects_invalid_daily_forcing(bad: str) -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    precip = pd.Series(1.0, index=dates)
    pet = pd.Series(0.0, index=dates)
    if bad == "offset":
        pet.index = dates + pd.Timedelta(days=1)
    elif bad == "gap":
        precip, pet = precip.iloc[[0, 2]], pet.iloc[[0, 2]]
    elif bad == "missing":
        pet.iloc[1] = np.nan
    elif bad == "negative":
        precip.iloc[1] = -1
    elif bad == "infinite":
        pet.iloc[1] = np.inf
    else:
        precip, pet = precip.iloc[:0], pet.iloc[:0]
    with pytest.raises(ValueError, match="GR6J"):
        GR6J(200, 0, 80, 2, 0.5, 4.5).simulate(precip, pet)


@pytest.mark.parametrize("position", range(6))
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_parameters_must_be_finite(position: int, value: float) -> None:
    params = [200, 0, 80, 2, 0.5, 4.5]
    params[position] = value
    with pytest.raises(ValueError, match="GR6J"):
        GR6J(*params)


@pytest.mark.parametrize("position", [0, 2, 3, 5])
@pytest.mark.parametrize("value", [0, -1])
def test_store_capacities_and_time_base_must_be_positive(position: int, value: float) -> None:
    params = [200, 0, 80, 2, 0.5, 4.5]
    params[position] = value
    with pytest.raises(ValueError, match="GR6J"):
        GR6J(*params)


def test_simulation_is_repeatable_and_keeps_timezone() -> None:
    dates = pd.date_range("2024-03-08", periods=7, freq="D", tz="America/New_York")
    precip = pd.Series([20, 0, 0, 0, 0, 0, 0], index=dates)
    pet = pd.Series(0.0, index=dates)
    model = GR6J(200, 0, 80, 2, 0.5, 4.5)
    first = model.simulate(precip, pet)
    second = model.simulate(precip, pet)
    pd.testing.assert_series_equal(first.streamflow, second.streamflow)
    assert first.streamflow.index.equals(dates)
    assert (first.exponential_store < 0).any()
