"""Conceptual rainfall-runoff modelling.

Implements the GR4J lumped conceptual model (Perrin, Michel & Andreassian,
2003), widely used in operational hydrology, and the five- and six-parameter
GR5J/GR6J daily runoff simulators.

The GR models simulate streamflow from precipitation and potential
evapotranspiration (PET) alone, without requiring observed discharge as
an input (unlike the statistical/ML models in this package, which learn
from historical streamflow). Calibration — finding the parameters that
best reproduce an observed discharge record — is a separate step handled
by :func:`calibrate`.

References
----------
Perrin, C., Michel, C., & Andreassian, V. (2003). Improvement of a
    parsimonious model for streamflow simulation. Journal of Hydrology,
    279(1-4), 275-289.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aquascope.models.cemaneige import CemaNeige

logger = logging.getLogger(__name__)

# Existing AquaScope GR4J search window, retained for compatibility.
# X1/X3 in mm, X2 in mm/day, X4 in days.
GR4J_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "X1": (1.0, 1500.0),  # production store capacity (mm)
    "X2": (-10.0, 5.0),  # groundwater exchange coefficient (mm/day)
    "X3": (1.0, 500.0),  # routing store capacity (mm)
    "X4": (0.5, 10.0),  # unit hydrograph time base (days)
}


# airGR 1.7.9 CreateCalibOptions: transform each endpoint of [-9.99, 9.99]
# with TransfoParam_GR5J/GR6J. These are algorithmic search defaults, not
# physical constraints or basin-specific parameter recommendations.
GR5J_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "X1": (math.exp(-9.99), math.exp(9.99)),
    "X2": (math.sinh(-9.99), math.sinh(9.99)),
    "X3": (math.exp(-9.99), math.exp(9.99)),
    "X4": (0.5, 20.0),
    "X5": (0.0, 1.0),
}
GR6J_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    **GR5J_PARAM_BOUNDS,
    "X5": (-1.998, 1.998),
    "X6": (math.exp(-9.99), math.exp(9.99)),
}


def _gr_to_calibration_space(name: str, value: float, model: str) -> float:
    """Map physical GR5J/GR6J parameters to airGR's search coordinates."""
    if name in {"X1", "X3", "X6"}:
        return math.log(value)
    if name == "X2":
        return math.asinh(value)
    if name == "X4":
        return (value - 0.5) * 19.98 / 19.5 - 9.99
    if name == "X5":
        return value * 19.98 - 9.99 if model == "gr5j" else value * 5.0
    return value  # CemaNeige CTG and Kf retain their existing physical scale.


def _gr_from_calibration_space(name: str, value: float, model: str) -> float:
    """Map search coordinates back to physical parameter units."""
    if name in {"X1", "X3", "X6"}:
        return math.exp(value)
    if name == "X2":
        return math.sinh(value)
    if name == "X4":
        return 0.5 + (value + 9.99) * 19.5 / 19.98
    if name == "X5":
        return (value + 9.99) / 19.98 if model == "gr5j" else value / 5.0
    return value


def _symmetric_unit_hydrograph(x4: float) -> np.ndarray:
    """Discrete ordinates of the symmetric daily unit hydrograph over 2*X4 days."""

    def cumulative(t: int) -> float:
        if t <= 0:
            return 0.0
        if t >= 2 * x4:
            return 1.0
        if t <= x4:
            return 0.5 * (t / x4) ** 2.5
        return 1.0 - 0.5 * (2 - t / x4) ** 2.5

    n = math.ceil(2 * x4)
    ordinates = np.array([cumulative(t) - cumulative(t - 1) for t in range(1, n + 1)])
    ordinates = np.clip(ordinates, 0, None)
    if ordinates.sum() > 0:
        ordinates = ordinates / ordinates.sum()
    return ordinates


def _production_store(
    p: np.ndarray, e: np.ndarray, x1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute effective rainfall and the daily production-store trajectory."""
    n = len(p)
    s = 0.3 * x1
    pr = np.empty(n)
    s_trace = np.empty(n)
    tanh = math.tanh
    for t in range(n):
        pt, et = p[t], e[t]
        if pt >= et:
            pn = pt - et
            ratio = s / x1
            tw = tanh(pn / x1)
            ps = (x1 * (1 - ratio * ratio) * tw) / (1 + ratio * tw)
            s += ps
            perc_input = pn - ps
        else:
            en = et - pt
            ratio = s / x1
            tw = tanh(en / x1)
            s -= (s * (2 - ratio) * tw) / (1 + (1 - ratio) * tw)
            perc_input = 0.0
        perc = s * (1 - (1 + (4.0 / 9.0 * s / x1) ** 4) ** -0.25)
        s -= perc
        pr[t] = perc + perc_input
        s_trace[t] = s
    return pr, s_trace


@dataclass
class GR4JResult:
    """Result of a GR4J simulation.

    Attributes
    ----------
    streamflow : pd.Series
        Simulated total streamflow (mm/day), aligned with the input index.
    production_store : pd.Series
        Production store level S (mm) at the end of each day.
    routing_store : pd.Series
        Routing store level R (mm) at the end of each day.
    params : dict
        The GR4J parameters (X1-X4) used for this simulation.
    """

    streamflow: pd.Series
    production_store: pd.Series
    routing_store: pd.Series
    params: dict[str, float]


class GR4J:
    """GR4J lumped conceptual rainfall-runoff model.

    A 4-parameter daily model with a production store, a unit-hydrograph
    routing scheme (90% via UH1/UH2 with a groundwater exchange term, 10%
    via UH2 alone), and a non-linear routing store.

    Parameters
    ----------
    x1 : float
        Production store capacity (mm). Typical range 1-1500.
    x2 : float
        Groundwater exchange coefficient (mm/day). Can be negative
        (water loss to deep aquifers) or positive (gain). Typical
        range -10 to 5.
    x3 : float
        Routing store capacity (mm). Typical range 1-500.
    x4 : float
        Unit hydrograph time base (days). Typical range 0.5-10.

    References
    ----------
    Perrin et al. (2003).
    """

    def __init__(self, x1: float = 350.0, x2: float = 0.0, x3: float = 90.0, x4: float = 1.7):
        self.x1 = float(x1)
        self.x2 = float(x2)
        self.x3 = float(x3)
        self.x4 = float(x4)

    @property
    def params(self) -> dict[str, float]:
        """Current parameter set as a dict."""
        return {"X1": self.x1, "X2": self.x2, "X3": self.x3, "X4": self.x4}

    def _unit_hydrographs(self) -> tuple[np.ndarray, np.ndarray]:
        """Build the discrete UH1 and UH2 ordinates from X4.

        UH1 spreads 90% of effective rainfall over ceil(X4) days using
        an S-curve based on a power-law of exponent 2.5. UH2 spreads the
        remaining flow (and the full delayed branch) over ceil(2*X4)
        days using the same S-curve shape, doubled in length.
        """
        x4 = self.x4

        def s_curve_1(t: float) -> float:
            if t <= 0:
                return 0.0
            if t >= x4:
                return 1.0
            return (t / x4) ** 2.5

        n1 = int(np.ceil(x4))
        uh1 = np.array([s_curve_1(t) - s_curve_1(t - 1) for t in range(1, n1 + 1)])
        uh1 = np.clip(uh1, 0, None)
        if uh1.sum() > 0:
            uh1 = uh1 / uh1.sum()
        return uh1, _symmetric_unit_hydrograph(x4)

    def simulate(
        self,
        precip: pd.Series,
        pet: pd.Series,
        warmup_days: int = 365,
    ) -> GR4JResult:
        """Run the GR4J model over a precipitation/PET time series.

        Parameters
        ----------
        precip : pd.Series
            Daily precipitation (mm/day), with a DatetimeIndex.
        pet : pd.Series
            Daily potential evapotranspiration (mm/day), aligned with
            *precip*.
        warmup_days : int
            Number of initial days used only to spin up store states;
            included in the returned series but typically excluded from
            skill-metric evaluation by the caller.

        Returns
        -------
        GR4JResult
            Simulated streamflow and store trajectories.
        """
        p = precip.values.astype(float)
        e = pet.values.astype(float)
        n = len(p)
        idx = precip.index

        x1, x2, x3 = self.x1, self.x2, self.x3
        uh1, uh2 = self._unit_hydrographs()

        # Initial store levels at 30% capacity (airGR convention).
        r = 0.3 * x3

        pr, s_trace = _production_store(p, e, x1)

        # 2. Unit hydrographs: the two causal convolutions of Pr, vectorised (identical to the
        #    day-by-day buffer shift they replace: q9[t] = 0.9 * sum_k pr[t-k] uh1[k]).
        q9 = 0.9 * np.convolve(pr, uh1)[:n]
        q1 = 0.1 * np.convolve(pr, uh2)[:n]

        # 3. Routing store and exchange: the second scalar loop.
        streamflow = np.empty(n)
        r_trace = np.empty(n)
        for t in range(n):
            exch = x2 * (r / x3) ** 3.5
            r = r + q9[t] + exch
            if r < 0.0:
                r = 0.0
            qr = r * (1 - (1 + (r / x3) ** 4) ** -0.25)
            r -= qr
            qd = q1[t] + exch
            if qd < 0.0:
                qd = 0.0
            streamflow[t] = qr + qd
            r_trace[t] = r

        return GR4JResult(
            streamflow=pd.Series(streamflow, index=idx, name="streamflow"),
            production_store=pd.Series(s_trace, index=idx, name="production_store"),
            routing_store=pd.Series(r_trace, index=idx, name="routing_store"),
            params=self.params,
        )

    @staticmethod
    def _net_rainfall_pet(p: float, e: float) -> tuple[float, float]:
        """Net rainfall (Pn) and net PET (En) for one day."""
        if p >= e:
            return p - e, 0.0
        return 0.0, e - p

    @staticmethod
    def _production_store_input(pn: float, s: float, x1: float) -> float:
        """Water added to the production store on a net-rainfall day."""
        ratio = s / x1
        tanh_term = np.tanh(pn / x1)
        return (x1 * (1 - ratio**2) * tanh_term) / (1 + ratio * tanh_term)

    @staticmethod
    def _production_store_evap(en: float, s: float, x1: float) -> float:
        """Water removed from the production store on a net-PET day."""
        ratio = s / x1
        tanh_term = np.tanh(en / x1)
        return (s * (2 - ratio) * tanh_term) / (1 + (1 - ratio) * tanh_term)


@dataclass
class GR5JResult:
    """Daily GR5J flow (mm/day), stores (mm), and signed total exchange (mm/day).

    `potential_exchange` is the unclipped exchange for one branch; `actual_exchange`
    sums the exchange realized in both branches after truncating losses.
    """

    streamflow: pd.Series
    production_store: pd.Series
    routing_store: pd.Series
    potential_exchange: pd.Series
    actual_exchange: pd.Series
    params: dict[str, float]


class GR5J:
    """Five-parameter daily GR model of Le Moine (2008) and Pushpalatha et al. (2011).

    X1/X3 are the production/routing capacities (mm), X2 is the signed
    groundwater exchange coefficient (mm/day), X4 is the hydrograph
    half-length (days), and X5 is the dimensionless exchange threshold.
    GR5J uses one shared symmetric hydrograph before the 90/10 flow split
    and computes potential exchange as X2 * (R/X3 - X5).
    See https://doi.org/10.1016/j.jhydrol.2011.09.034 for the model framework.
    """

    def __init__(self, x1: float, x2: float, x3: float, x4: float, x5: float):
        self.x1, self.x2, self.x3, self.x4, self.x5 = map(float, (x1, x2, x3, x4, x5))
        if not all(math.isfinite(v) for v in self.params.values()):
            raise ValueError("GR5J parameters must be finite")
        if min(self.x1, self.x3, self.x4) <= 0:
            raise ValueError("GR5J X1, X3 and X4 must be positive")

    @property
    def params(self) -> dict[str, float]:
        """Current parameter set as a dict."""
        return {"X1": self.x1, "X2": self.x2, "X3": self.x3, "X4": self.x4, "X5": self.x5}

    def simulate(self, precip: pd.Series, pet: pd.Series) -> GR5JResult:
        """Simulate aligned daily precipitation and PET (both in mm/day).

        Starts with production and routing stores at 30% and 50% of capacity,
        respectively, and an empty hydrograph. No implicit warm-up or date
        trimming is performed. Pass any spin-up forcing explicitly as a prefix.
        """
        idx = precip.index
        if (
            not isinstance(idx, pd.DatetimeIndex)
            or not len(idx)
            or not idx.equals(pet.index)
            or idx.hasnans
            or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq="D"))
        ):
            raise ValueError("GR5J requires non-empty, aligned consecutive daily series")
        p = precip.to_numpy(dtype=float, na_value=np.nan)
        e = pet.to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(p).all() and np.isfinite(e).all()) or (p < 0).any() or (e < 0).any():
            raise ValueError("GR5J precipitation and PET must be finite and non-negative")

        pr, storage = _production_store(p, e, self.x1)
        routed = np.convolve(pr, _symmetric_unit_hydrograph(self.x4))[: len(pr)]
        r = 0.5 * self.x3
        q = np.empty(len(idx))
        routing = np.empty(len(idx))
        potential = np.empty(len(idx))
        actual = np.empty(len(idx))
        for t, runoff in enumerate(routed):
            exchange = self.x2 * (r / self.x3 - self.x5)
            routed_before = r + 0.9 * runoff
            direct_before = 0.1 * runoff
            # Neither branch can lose more water than is available.
            routed_exchange = max(-routed_before, exchange)
            direct_exchange = max(-direct_before, exchange)
            r = routed_before + routed_exchange
            out = r * (1 - (1 + (r / self.x3) ** 4) ** -0.25)
            r -= out
            q[t] = out + direct_before + direct_exchange
            routing[t] = r
            potential[t] = exchange
            actual[t] = routed_exchange + direct_exchange

        return GR5JResult(
            streamflow=pd.Series(q, index=idx, name="streamflow"),
            production_store=pd.Series(storage, index=idx, name="production_store"),
            routing_store=pd.Series(routing, index=idx, name="routing_store"),
            potential_exchange=pd.Series(potential, index=idx, name="potential_exchange"),
            actual_exchange=pd.Series(actual, index=idx, name="actual_exchange"),
            params=self.params,
        )


@dataclass
class GR6JResult:
    """Daily GR6J flow, store levels, and signed groundwater exchange.

    Flow and exchange are in mm/day; all three stores are in mm. The
    exponential store can be negative. ``potential_exchange`` is the
    exchange applied to each branch before limiting losses in the routing
    and direct branches. ``actual_exchange`` sums those two realized
    exchanges and the unrestricted exponential-store exchange.
    """

    streamflow: pd.Series
    production_store: pd.Series
    routing_store: pd.Series
    exponential_store: pd.Series
    potential_exchange: pd.Series
    actual_exchange: pd.Series
    params: dict[str, float]


class GR6J:
    """Six-parameter daily GR model with an exponential routing store.

    Parameters
    ----------
    x1 : float
        Production store capacity (mm), positive.
    x2 : float
        Signed groundwater exchange coefficient (mm/day).
    x3 : float
        Nonlinear routing store capacity (mm), positive.
    x4 : float
        Unit hydrograph time constant (days), positive.
    x5 : float
        Dimensionless groundwater exchange threshold.
    x6 : float
        Exponential store depletion coefficient (mm), positive.

    Notes
    -----
    The production store and the two unit hydrographs follow GR4J. Of the
    UH1 outflow (90% of effective rainfall), 60% feeds the nonlinear store
    and 40% feeds the exponential store. UH2 carries the remaining 10% to
    the direct branch. Potential exchange is X2 * (R/X3 - X5), evaluated
    before the day's routing-store inflow. Numerical exponential-store
    branches follow the airGR 1.7.9 reference implementation.

    References
    ----------
    Pushpalatha et al. (2011), A downward structural sensitivity analysis
    of hydrological models to improve low-flow simulation.
    https://doi.org/10.1016/j.jhydrol.2011.09.034
    """

    def __init__(self, x1: float, x2: float, x3: float, x4: float, x5: float, x6: float):
        self.x1, self.x2, self.x3, self.x4, self.x5, self.x6 = map(float, (x1, x2, x3, x4, x5, x6))
        if not all(math.isfinite(v) for v in self.params.values()):
            raise ValueError("GR6J parameters must be finite")
        if min(self.x1, self.x3, self.x4, self.x6) <= 0:
            raise ValueError("GR6J X1, X3, X4 and X6 must be positive")

    @property
    def params(self) -> dict[str, float]:
        """Current parameter set as a dict."""
        return {
            "X1": self.x1,
            "X2": self.x2,
            "X3": self.x3,
            "X4": self.x4,
            "X5": self.x5,
            "X6": self.x6,
        }

    def simulate(self, precip: pd.Series, pet: pd.Series) -> GR6JResult:
        """Simulate non-empty, aligned consecutive daily forcing in mm/day.

        Precipitation and PET must have matching DatetimeIndexes and finite,
        non-negative values. Each call starts with production/routing stores
        at 30%/50% of capacity, an exponential store of zero, and empty unit
        hydrographs. Include spin-up forcing explicitly; all supplied days
        are returned without trimming. Calibration is a separate task.
        """
        idx = precip.index
        if (
            not isinstance(idx, pd.DatetimeIndex)
            or not len(idx)
            or not idx.equals(pet.index)
            or idx.hasnans
            or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq="D"))
        ):
            raise ValueError("GR6J requires non-empty, aligned consecutive daily series")
        p = precip.to_numpy(dtype=float, na_value=np.nan)
        e = pet.to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(p).all() and np.isfinite(e).all()) or (p < 0).any() or (e < 0).any():
            raise ValueError("GR6J precipitation and PET must be finite and non-negative")

        pr, storage = _production_store(p, e, self.x1)
        uh1, uh2 = GR4J(x4=self.x4)._unit_hydrographs()
        q9 = 0.9 * np.convolve(pr, uh1)[: len(pr)]
        q1 = 0.1 * np.convolve(pr, uh2)[: len(pr)]
        r = 0.5 * self.x3
        exponential = 0.0
        q = np.empty(len(idx))
        routing = np.empty(len(idx))
        exponential_trace = np.empty(len(idx))
        potential = np.empty(len(idx))
        actual = np.empty(len(idx))
        for t in range(len(idx)):
            exchange = self.x2 * (r / self.x3 - self.x5)
            routed_before = r + 0.6 * q9[t]
            routed_exchange = max(-routed_before, exchange)
            direct_exchange = max(-q1[t], exchange)
            r = routed_before + routed_exchange
            routed_out = r * (1 - (1 + (r / self.x3) ** 4) ** -0.25)
            r -= routed_out

            # Negative storage is part of GR6J's exponential recession.
            exponential += 0.4 * q9[t] + exchange
            ratio = max(-33.0, min(33.0, exponential / self.x6))
            if ratio > 7.0:
                exponential_out = exponential + self.x6 / math.exp(ratio)
            elif ratio < -7.0:
                exponential_out = self.x6 * math.exp(ratio)
            else:
                exponential_out = self.x6 * math.log1p(math.exp(ratio))
            exponential -= exponential_out

            q[t] = max(0.0, routed_out + q1[t] + direct_exchange + exponential_out)
            routing[t] = r
            exponential_trace[t] = exponential
            potential[t] = exchange
            actual[t] = routed_exchange + direct_exchange + exchange

        return GR6JResult(
            streamflow=pd.Series(q, index=idx, name="streamflow"),
            production_store=pd.Series(storage, index=idx, name="production_store"),
            routing_store=pd.Series(routing, index=idx, name="routing_store"),
            exponential_store=pd.Series(exponential_trace, index=idx, name="exponential_store"),
            potential_exchange=pd.Series(potential, index=idx, name="potential_exchange"),
            actual_exchange=pd.Series(actual, index=idx, name="actual_exchange"),
            params=self.params,
        )


GR_MODEL_CLASSES: dict[str, type[GR4J] | type[GR5J] | type[GR6J]] = {
    "gr4j": GR4J,
    "gr5j": GR5J,
    "gr6j": GR6J,
}
GR_MODEL_PARAM_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "gr4j": GR4J_PARAM_BOUNDS,
    "gr5j": GR5J_PARAM_BOUNDS,
    "gr6j": GR6J_PARAM_BOUNDS,
}


@dataclass
class CalibrationResult:
    """Result of calibrating a daily GR model against observed discharge.

    Attributes
    ----------
    params : dict
        Best-fit parameters in physical units (X1-X4, X1-X5 or X1-X6,
        plus CTG/Kf when CemaNeige forcing was supplied).
    objective_value : float
        Final objective function value (the metric being optimized,
        negated internally for minimization — reported here in its
        natural sign, e.g. KGE = 0.85 means a good fit).
    objective_name : str
        Name of the objective used ("nse", "kge", or "log_nse").
    n_iterations : int
        Number of optimizer iterations/generations completed.
    simulated : pd.Series
        Streamflow simulated with the best-fit parameters over the
        full (warmup + evaluation) period.
    """

    params: dict[str, float]
    objective_value: float
    objective_name: str
    n_iterations: int
    simulated: pd.Series


def _calibration_observations(
    observed: pd.Series,
    warmup_days: int,
    objective: str,
    objective_fn: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """Reject an undefined scoring domain before starting an optimizer."""
    if (
        isinstance(warmup_days, (bool, np.bool_))
        or not isinstance(warmup_days, (int, np.integer))
        or not 0 <= warmup_days < len(observed)
    ):
        raise ValueError("Calibration warm-up must leave observations to evaluate.")
    values: np.ndarray = observed.iloc[warmup_days:].to_numpy(dtype=float, na_value=np.nan)
    if np.isfinite(values).sum() < 2:
        raise ValueError(f"Cannot evaluate {objective} on the post-warm-up observations.")
    with np.errstate(divide="ignore", invalid="ignore"):
        reference_score = objective_fn(values, values)
    if not np.isfinite(reference_score):
        raise ValueError(f"Cannot evaluate {objective} on the post-warm-up observations.")
    return values


def calibrate(
    precip: pd.Series | CemaNeige,
    pet: pd.Series,
    observed: pd.Series,
    objective: str = "kge",
    warmup_days: int = 365,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    seed: int | None = 42,
    maxiter: int = 100,
    *,
    model: str = "gr4j",
) -> CalibrationResult:
    """Calibrate GR4J, GR5J or GR6J parameters against observed discharge.

    Uses ``scipy.optimize.differential_evolution`` (a global optimizer,
    avoiding a SCE-UA dependency) to find the selected model's parameters that
    maximizes the chosen objective function over the post-warmup period.

    Parameters
    ----------
    precip : pd.Series or CemaNeige
        Daily precipitation (mm/day), or prepared elevation-band forcing to fit
        the two CemaNeige snow parameters CTG and Kf alongside the GR parameters.
    pet : pd.Series
        Daily potential evapotranspiration (mm/day).
    observed : pd.Series
        Observed daily discharge (mm/day), aligned with *precip*/*pet*.
    objective : str
        One of ``"nse"``, ``"kge"``, ``"log_nse"``. Higher is better for
        all three; the optimizer internally minimizes the negative.
    warmup_days : int
        Initial days excluded from the objective calculation (but still
        simulated, to spin up store states).
    param_bounds : dict, optional
        Override physical bounds for any of the selected model's X1-X4/5/6
        and, when using CemaNeige, CTG
        (default 0–1) and Kf (default 0–10 mm per degree C per day).
        Equal bounds hold a parameter fixed.
    seed : int, optional
        Random seed for reproducibility.
    maxiter : int
        Maximum optimizer generations.
    model : str
        ``"gr4j"`` (default), ``"gr5j"`` or ``"gr6j"``. The GR4J search
        retains its existing bounds and physical coordinates. GR5J/GR6J use
        airGR 1.7.9's transformed search coordinates and default search ranges;
        caller-supplied bounds and returned parameters remain in physical units.

    Returns
    -------
    CalibrationResult
    """
    from scipy.optimize import differential_evolution

    from aquascope.analysis import metrics as metrics_module

    objective_fns = {
        "nse": metrics_module.nse,
        "kge": metrics_module.kge,
        "log_nse": metrics_module.log_nse,
    }
    if objective not in objective_fns:
        raise ValueError(f"Unknown objective '{objective}'. Choose from {list(objective_fns)}.")
    objective_fn = objective_fns[objective]

    model_classes: dict[str, type[GR4J] | type[GR5J] | type[GR6J]] = {
        "gr4j": GR4J,
        "gr5j": GR5J,
        "gr6j": GR6J,
    }
    default_bounds = {
        "gr4j": GR4J_PARAM_BOUNDS,
        "gr5j": GR5J_PARAM_BOUNDS,
        "gr6j": GR6J_PARAM_BOUNDS,
    }
    if model not in model_classes:
        raise ValueError(f"Unknown model '{model}'. Choose from {list(model_classes)}.")
    model_class = model_classes[model]
    bounds = dict(default_bounds[model])
    order = list(bounds)
    n_gr_params = len(order)
    if isinstance(precip, CemaNeige) and (
        not precip.index.equals(pet.index) or not precip.index.equals(observed.index)
    ):
        raise ValueError("CemaNeige, PET and observed discharge must cover the same dates.")
    if (
        isinstance(warmup_days, (bool, np.bool_))
        or not isinstance(warmup_days, (int, np.integer))
        or not 0 <= warmup_days < len(observed)
    ):
        raise ValueError("Calibration warm-up must leave observations to evaluate.")
    if isinstance(precip, CemaNeige):
        if not np.isfinite(pet.to_numpy(dtype=float)).all() or (pet < 0).any():
            raise ValueError("Daily PET must be finite and non-negative.")
        snow_observed = observed.iloc[warmup_days:].to_numpy(dtype=float, na_value=np.nan)
        if not 0 <= warmup_days < len(observed) or not np.isfinite(snow_observed).any():
            raise ValueError("CemaNeige calibration requires observations after the warm-up period.")
        bounds.update({"CTG": (0.0, 1.0), "Kf": (0.0, 10.0)})
        order.extend(["CTG", "Kf"])
    if param_bounds:
        if model != "gr4j" and (unknown := set(param_bounds) - set(order)):
            raise ValueError(f"Unknown calibration bounds for {model}: {sorted(unknown)}")
        bounds.update(param_bounds)
    if isinstance(precip, CemaNeige):
        low, high = bounds["CTG"]
        k_min, k_max = bounds["Kf"]
        if not (0 <= low <= high <= 1 and 0 <= k_min <= k_max < np.inf):
            raise ValueError("Calibration bounds must keep CTG in [0, 1] and Kf finite and non-negative.")
    bounds_list = [bounds[k] for k in order]

    if model != "gr4j":
        idx = precip.index
        if (
            not isinstance(idx, pd.DatetimeIndex)
            or not len(idx)
            or idx.hasnans
            or not idx.equals(pet.index)
            or not idx.equals(observed.index)
            or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq="D"))
        ):
            raise ValueError(f"{model} calibration requires aligned consecutive daily dates.")
        if not np.isfinite(observed.iloc[warmup_days:].to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("Calibration requires finite observations after the warm-up period.")
        forcing = [pet] if isinstance(precip, CemaNeige) else [precip, pet]
        for series in forcing:
            values = series.to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Calibration forcing must be finite and non-negative.")
        for name in order:
            low, high = bounds[name]
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"Calibration bounds for {name} must be finite and ordered.")
            if name in {"X1", "X3", "X4", "X6"} and low <= 0:
                raise ValueError(f"Calibration bounds for {name} must be positive.")
        search_bounds = [
            (_gr_to_calibration_space(name, low, model), _gr_to_calibration_space(name, high, model))
            for name, (low, high) in zip(order, bounds_list, strict=True)
        ]
    else:
        search_bounds = bounds_list

    obs_eval = _calibration_observations(observed, warmup_days, objective, objective_fn)

    def simulate(x: np.ndarray) -> pd.Series:
        physical = decode(x)
        rainfall_model = model_class(*(float(v) for v in physical[:n_gr_params]))
        liquid = (
            precip.simulate(ctg=float(physical[n_gr_params]), kf=float(physical[n_gr_params + 1])).liquid
            if isinstance(precip, CemaNeige)
            else precip
        )
        return rainfall_model.simulate(liquid, pet).streamflow

    def decode(x: np.ndarray) -> list[float]:
        if model == "gr4j":
            return [float(v) for v in x]
        # Keep fixed values exact and roundoff at transformed endpoints inside
        # the caller's physical bounds.
        return [
            low if low == high else min(high, max(low, _gr_from_calibration_space(name, float(v), model)))
            for name, v, (low, high) in zip(order, x, bounds_list, strict=True)
        ]

    def neg_objective(x: np.ndarray) -> float:
        sim_eval = simulate(x).values[warmup_days:]
        score = objective_fn(obs_eval, sim_eval)
        if not np.isfinite(score):
            return 1e6  # heavily penalize degenerate parameter sets
        return -score

    opt_result = differential_evolution(
        neg_objective,
        bounds=search_bounds,
        seed=seed,
        maxiter=maxiter,
        polish=True,
        tol=1e-6,
    )
    best_simulated = simulate(opt_result.x)
    if not np.isfinite(objective_fn(obs_eval, best_simulated.values[warmup_days:])):
        raise ValueError(f"No finite {objective} score found within the {model} calibration bounds.")

    best_params = dict(zip(order, (float(v) for v in decode(opt_result.x)), strict=True))

    return CalibrationResult(
        params=best_params,
        objective_value=float(-opt_result.fun),
        objective_name=objective,
        n_iterations=int(opt_result.nit),
        simulated=best_simulated,
    )


# ── Snow: a degree-day store in front of GR4J ─────────────────────────────

#: Bounds for the two snow parameters: the degree-day factor (mm per degree C per day) and the
#: temperature (degree C) around which precipitation turns to snow and the pack melts.
SNOW_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "DDF": (0.5, 8.0),
    "T0": (-2.0, 3.0),
}


def degree_day_snow(precip: pd.Series, temperature: pd.Series, ddf: float = 3.0, t0: float = 0.0) -> pd.Series:
    """Liquid water reaching the ground (rain plus melt, mm/day) from a single-layer degree-day snow store.

    Precipitation is snow below ``t0 - 1`` degrees C, rain above ``t0 + 1``
    and a linear mix between; the pack melts at ``ddf * (T - t0)`` mm/day
    when the day is warmer than ``t0``. This is the temperature-index approach
    that snow-affected catchments put in front of GR4J (Hock 2003; the
    CemaNeige module of airGR is a refinement of it). Without it GR4J turns
    winter snowfall into winter runoff and misses the spring freshet.

    Hock, R. (2003). Temperature index melt modelling in mountain areas. J. Hydrol., 282, 104-115.
    """
    p = precip.to_numpy(dtype=float)
    t = temperature.reindex(precip.index).to_numpy(dtype=float)
    out = np.empty(len(p))
    pack = 0.0
    lo, hi = t0 - 1.0, t0 + 1.0
    for i in range(len(p)):
        pi, ti = p[i], t[i]
        if not math.isfinite(pi):
            pi = 0.0
        if not math.isfinite(ti):
            ti = t0 + 1.0
        frac = 1.0 if ti <= lo else 0.0 if ti >= hi else (hi - ti) / (hi - lo)
        pack += pi * frac
        melt = ddf * (ti - t0) if ti > t0 else 0.0
        if melt > pack:
            melt = pack
        pack -= melt
        out[i] = pi * (1.0 - frac) + melt
    return pd.Series(out, index=precip.index, name="liquid_input")


def calibrate_snow(
    precip: pd.Series,
    pet: pd.Series,
    temperature: pd.Series,
    observed: pd.Series,
    objective: str = "kge",
    warmup_days: int = 365,
    seed: int | None = 42,
    maxiter: int = 100,
) -> CalibrationResult:
    """Calibrate GR4J with the degree-day snow store (six parameters: X1-X4, DDF, T0) against observed flow.

    The same differential-evolution search as :func:`calibrate`; the result's
    ``params`` carries all six, and :func:`degree_day_snow` with DDF and T0
    reproduces the liquid input the four GR4J parameters were fitted to.
    """
    from scipy.optimize import differential_evolution

    from aquascope.analysis import metrics as metrics_module

    objective_fns = {"nse": metrics_module.nse, "kge": metrics_module.kge, "log_nse": metrics_module.log_nse}
    if objective not in objective_fns:
        raise ValueError(f"Unknown objective '{objective}'. Choose from {list(objective_fns)}.")
    objective_fn = objective_fns[objective]
    order = ["X1", "X2", "X3", "X4", "DDF", "T0"]
    bounds = {**GR4J_PARAM_BOUNDS, **SNOW_PARAM_BOUNDS}
    obs_eval = _calibration_observations(observed, warmup_days, objective, objective_fn)

    def run(x: np.ndarray) -> pd.Series:
        liquid = degree_day_snow(precip, temperature, ddf=x[4], t0=x[5])
        return GR4J(x1=x[0], x2=x[1], x3=x[2], x4=x[3]).simulate(liquid, pet, warmup_days=warmup_days).streamflow

    def neg_objective(x: np.ndarray) -> float:
        score = objective_fn(obs_eval, run(x).values[warmup_days:])
        return 1e6 if not np.isfinite(score) else -score

    opt = differential_evolution(neg_objective, bounds=[bounds[k] for k in order], seed=seed, maxiter=maxiter,
                                 polish=False, tol=1e-6)
    best_simulated = run(opt.x)
    if not np.isfinite(objective_fn(obs_eval, best_simulated.values[warmup_days:])):
        raise ValueError(f"No finite {objective} score found within the GR4J snow calibration bounds.")
    best = dict(zip(order, (float(v) for v in opt.x), strict=True))
    return CalibrationResult(params=best, objective_value=float(-opt.fun), objective_name=objective,
                             n_iterations=int(opt.nit), simulated=best_simulated)


# ── Uncertainty quantification ────────────────────────────────────────────


@dataclass
class GR4JProbabilisticResult:
    """Probabilistic GR4J prediction.

    Attributes
    ----------
    median : pd.Series
        Central (q=0.5) streamflow estimate (mm/day).
    quantiles : dict[float, pd.Series]
        Predictive quantile bands keyed by quantile level (e.g. 0.05,
        0.95), each a streamflow series aligned with the input index.
        Bands are non-negative and monotonic in the quantile level.
    params : dict
        Calibrated GR4J parameters (X1-X4) underlying the prediction.
    method : str
        How the bands were produced: ``"residual"`` or ``"ensemble"``.
    """

    median: pd.Series
    quantiles: dict[float, pd.Series]
    params: dict[str, float]
    method: str


def residual_quantile_bands(
    simulated: pd.Series,
    observed: pd.Series,
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    *,
    warmup_days: int = 0,
    heteroscedastic: bool = False,
    eps: float = 1e-6,
) -> dict[float, pd.Series]:
    """Predictive quantile bands from the empirical residual distribution.

    Fits residuals ``obs - sim`` over the post-warmup period, then offsets the
    simulated series by their quantiles. With ``heteroscedastic=True`` the
    residuals are taken relative to flow magnitude — ``(obs - sim) / (sim +
    eps)`` — so bands widen at high flows, which better matches streamflow
    error structure. Bands are clipped to be non-negative and sorted so that
    lower quantiles never exceed higher ones at any time step.
    """
    sim = simulated.astype(float)
    obs = observed.astype(float)
    sim_eval = sim.values[warmup_days:]
    obs_eval = obs.values[warmup_days:]
    mask = np.isfinite(sim_eval) & np.isfinite(obs_eval)
    se, oe = sim_eval[mask], obs_eval[mask]
    if len(se) == 0:
        raise ValueError("No finite paired (simulated, observed) values for residuals.")

    qs = sorted(quantiles)
    sim_all = sim.values
    if heteroscedastic:
        rel = (oe - se) / (se + eps)
        offsets = [np.quantile(rel, q) * (sim_all + eps) for q in qs]
    else:
        resid = oe - se
        offsets = [np.full_like(sim_all, np.quantile(resid, q)) for q in qs]

    stacked = np.clip(np.vstack([sim_all + off for off in offsets]), 0.0, None)
    # Enforce monotonicity across quantile levels per time step (clipping at 0
    # can otherwise tie or invert the lowest bands).
    stacked = np.sort(stacked, axis=0)
    return {
        q: pd.Series(stacked[i], index=sim.index, name=f"q{q:g}")
        for i, q in enumerate(qs)
    }


def _parameter_ensemble_bands(
    best_params: dict[str, float],
    precip: pd.Series,
    pet: pd.Series,
    quantiles: Sequence[float],
    n_members: int,
    perturb: float,
    seed: int | None,
    warmup_days: int,
) -> dict[float, pd.Series]:
    """Quantile bands from an ensemble of parameter-perturbed simulations.

    Each member adds Gaussian noise (sigma = ``perturb`` x the parameter's
    bound width) to the calibrated X1-X4, clipped to the GR4J bounds, then
    simulates. Bands are the empirical quantiles across members per time step.
    """
    rng = np.random.default_rng(seed)
    order = ["X1", "X2", "X3", "X4"]
    sims = []
    for _ in range(n_members):
        p = {}
        for k in order:
            lo, hi = GR4J_PARAM_BOUNDS[k]
            val = best_params[k] + rng.normal(0.0, perturb * (hi - lo))
            p[k] = float(np.clip(val, lo, hi))
        model = GR4J(x1=p["X1"], x2=p["X2"], x3=p["X3"], x4=p["X4"])
        sims.append(model.simulate(precip, pet, warmup_days=warmup_days).streamflow.values)
    ens = np.vstack(sims)
    idx = precip.index
    return {
        q: pd.Series(np.clip(np.quantile(ens, q, axis=0), 0.0, None), index=idx, name=f"q{q:g}")
        for q in sorted(quantiles)
    }


def predict_quantiles(
    precip: pd.Series,
    pet: pd.Series,
    observed: pd.Series,
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    *,
    method: str = "residual",
    objective: str = "kge",
    warmup_days: int = 365,
    heteroscedastic: bool = True,
    n_members: int = 50,
    perturb: float = 0.05,
    seed: int | None = 42,
    maxiter: int = 100,
) -> GR4JProbabilisticResult:
    """Calibrate GR4J and produce calibrated predictive quantile bands.

    Two methods:

    - ``"residual"`` (default): the deterministic simulation offset by
      empirical residual quantiles (see :func:`residual_quantile_bands`).
      Fast, and the natural citable path for adding UQ to GR4J.
    - ``"ensemble"``: an ensemble of parameter-perturbed simulations
      (see :func:`_parameter_ensemble_bands`). Captures parameter
      uncertainty but is ``n_members`` times more expensive.

    The deterministic :meth:`GR4J.simulate` path is unchanged; UQ is opt-in.
    """
    if method not in ("residual", "ensemble"):
        raise ValueError(f"method must be 'residual' or 'ensemble'; got {method!r}.")

    cal = calibrate(
        precip,
        pet,
        observed,
        objective=objective,
        warmup_days=warmup_days,
        seed=seed,
        maxiter=maxiter,
    )
    best = GR4J(**{k.lower(): v for k, v in cal.params.items()})
    sim = best.simulate(precip, pet, warmup_days=warmup_days).streamflow

    qs = sorted(quantiles)
    if method == "residual":
        bands = residual_quantile_bands(
            sim, observed, qs, warmup_days=warmup_days, heteroscedastic=heteroscedastic
        )
    else:
        bands = _parameter_ensemble_bands(
            cal.params, precip, pet, qs, n_members, perturb, seed, warmup_days
        )

    median = bands.get(0.5, sim)
    return GR4JProbabilisticResult(
        median=median, quantiles=bands, params=cal.params, method=method
    )
