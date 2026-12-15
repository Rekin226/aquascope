"""GR5J daily simulation against a versioned independent airGR reference."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aquascope.models.rainfall_runoff import GR5J

REFERENCE = Path(__file__).resolve().parents[1] / "fixtures/gr5j/airgr-gr5j-1.7.9.csv"


@pytest.mark.parametrize("case", ["exchange_gain_and_loss", "exchange_off"])
def test_matches_airgr_daily_trace(case: str) -> None:
    data = pd.read_csv(REFERENCE, parse_dates=["date"], index_col="date")
    data = data.loc[data["case"] == case]
    params = {f"x{i}": float(data[f"X{i}"].iloc[0]) for i in range(1, 6)}
    actual = GR5J(**params).simulate(data["precip_mm_day"], data["pet_mm_day"])

    for series, column in (
        (actual.streamflow, "Qsim_mm_day"),
        (actual.production_store, "Prod_mm"),
        (actual.routing_store, "Rout_mm"),
        (actual.potential_exchange, "Exch_mm_day"),
        (actual.actual_exchange, "AExch_mm_day"),
    ):
        assert series.index.equals(data.index)
        np.testing.assert_allclose(series, data[column], rtol=0, atol=1e-6)
    assert len(data) == 64
    assert (actual.streamflow >= 0).all()


def test_exchange_cannot_extract_more_than_available() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    forcing = pd.Series(0.0, index=dates)
    trace = GR5J(200, 100, 80, 2, 1).simulate(forcing, forcing)
    assert trace.potential_exchange.iloc[0] == -50
    assert (trace.streamflow == 0).all()
    assert (trace.routing_store == 0).all()
    assert trace.actual_exchange.iloc[0] > 2 * trace.potential_exchange.iloc[0]


@pytest.mark.parametrize("bad", ["offset", "gap", "missing", "negative"])
def test_rejects_invalid_daily_forcing(bad: str) -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    precip = pd.Series(1.0, index=dates)
    pet = pd.Series(0.0, index=dates)
    if bad == "offset":
        pet.index = dates + pd.Timedelta(days=1)
    elif bad == "gap":
        precip = precip.iloc[[0, 2]]
        pet = pet.iloc[[0, 2]]
    elif bad == "missing":
        pet.iloc[1] = np.nan
    else:
        pet.iloc[1] = -1
    with pytest.raises(ValueError, match="GR5J"):
        GR5J(200, 0, 80, 2, 0.5).simulate(precip, pet)


@pytest.mark.parametrize("values", [(0, 0, 80, 2, 0), (200, 0, 80, np.inf, 0)])
def test_rejects_invalid_parameters(values: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="GR5J"):
        GR5J(*values)
