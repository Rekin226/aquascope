# API reference

Auto-generated from the AquaScope source. Every public function, class, and method appears below, with its docstring rendered in NumPy style.

If you're looking for a guided introduction, start with [Getting started](getting_started.md) or [Features](features.md). This page is the exhaustive reference.

---

## High-level API

The most common entry points live in `aquascope.api`:

::: aquascope.api
    options:
      show_root_heading: true
      show_source: true
      members_order: source
      separate_signature: true
      docstring_section_style: table

---

## Data collectors

38 unified collectors. Every collector returns records in the same Pydantic schema.

::: aquascope.collectors
    options:
      show_root_heading: true
      show_source: false
      members_order: source
      filters: ["!^_"]

---

## AI engine: methodology recommender

::: aquascope.ai_engine
    options:
      show_root_heading: true
      show_source: false
      members_order: source
      filters: ["!^_"]

---

## Hydrological analysis

Flood-frequency analysis, baseflow separation, rating curves, signatures.

::: aquascope.hydrology
    options:
      show_root_heading: true
      show_source: false
      members_order: source
      filters: ["!^_"]

---

## Daily rainfall-runoff simulation

`GR6J` accepts daily precipitation and potential evapotranspiration in mm/day.
Both inputs must be non-empty pandas Series with the same consecutive daily
DatetimeIndex and finite, non-negative values.

```python
import pandas as pd

from aquascope.models.rainfall_runoff import GR6J

dates = pd.date_range("2024-01-01", periods=365, freq="D")
precip = pd.Series([8.0, 0.0, 0.0, 2.0, 0.0] * 73, index=dates)
pet = pd.Series(1.5, index=dates)
model = GR6J(x1=242.257, x2=0.637, x3=53.517, x4=2.218, x5=0.424, x6=4.759)
result = model.simulate(precip, pet)
daily_flow = result.streamflow  # mm/day
```

This example uses synthetic forcing. Parameters need calibration and independent
validation before interpreting a real catchment's discharge. The existing
`calibrate()` function fits GR4J; it does not calibrate GR6J.

Each `simulate()` call starts afresh: the production store contains 30% of X1,
the routing store contains 50% of X3, the exponential store is zero and the two
unit hydrographs are empty. Include any spin-up days in the input and exclude
them from evaluation yourself. The result contains every supplied day.

`production_store`, `routing_store` and `exponential_store` are end-of-day levels
in mm. Negative exponential storage is part of the model. `potential_exchange`
is the signed exchange before clipping losses in the nonlinear routing and
direct branches. `actual_exchange` sums the realized exchanges in those two
branches and the unrestricted exchange in the exponential branch. Both exchange
series are in mm/day; they are positive for a catchment gain and negative for a
loss. X1, X3, X4 and X6 must be positive; all six parameters must be finite. X6 is
an exponential-store depletion coefficient in mm.

The simulator follows the daily model of
[Pushpalatha et al. (2011)](https://doi.org/10.1016/j.jhydrol.2011.09.034).
The independent comparison uses the versioned
[airGR 1.7.9 GR6J implementation](https://github.com/cran/airGR/blob/1.7.9/src/frun_GR6J.f90).
Agreement with a numerical reference checks implementation consistency; it does
not establish fit to observed catchment flows.

::: aquascope.models.rainfall_runoff.GR6J

::: aquascope.models.rainfall_runoff.GR6JResult

---

## Agricultural water management

FAO-56 Penman–Monteith, crop water requirements, soil water balance.

::: aquascope.agri
    options:
      show_root_heading: true
      show_source: false
      members_order: source
      filters: ["!^_"]

---

## Visualization

::: aquascope.viz
    options:
      show_root_heading: true
      show_source: false
      members_order: source
      filters: ["!^_"]
