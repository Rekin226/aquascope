# Groundwater recharge and GRACE anomalies

Explore synthetic recharge estimation, idealized aquifer hydraulics, and regional GRACE-like storage trends with AquaScope.

Runtime: approximately 15 seconds on a laptop (environment-dependent). Source: [`Open the tutorial notebook`](https://github.com/Rekin226/aquascope/blob/main/notebooks/09_groundwater_recharge.ipynb).

!!! note "Synthetic data"
    Every series is synthetic, generated with a fixed random seed. The imposed TWS trend is −10 mm/year and the pumping-test parameters are T = 500 m²/day and S = 0.001. The recharge, pumping, and GRACE examples are **separately generated demonstrations**, not one calibrated, water-budget-consistent aquifer or basin. No result describes a real aquifer.

## The scenario

The tutorial demonstrates three distinct uses of `aquascope.groundwater`:

1. **Recharge:** a simple positive-rise Water Table Fluctuation (WTF) estimate from an unconfined-aquifer well record.
2. **Aquifer hydraulics:** Theis and Cooper–Jacob solutions for an idealized confined-aquifer pumping test.
3. **GRACE-like storage:** a synthetic residual `GWS = TWS − SM − SW`, linear trend, and raw-series z-score extremes.

For the GRACE subtraction, TWS, soil moisture (SM), and surface water (SW) must share **units, dates, spatial support, and reference baseline**. Snow, ice, and other omitted storage are assumed negligible in this example; real basins require a justified component budget.

## What this shows about AquaScope

- **`water_table_fluctuation`** converts positive water-level changes to an approximate recharge rate using an assumed specific yield (`Sy = 0.1`). This is an unconfined-aquifer, recharge-driven-head approximation; other causes of head change and measurement noise can affect it, and the helper does not correct recession during recharge.
- **`theis_drawdown`, `cooper_jacob`, `estimate_transmissivity`** simulate and fit a pumping test. The model assumes a homogeneous, isotropic, laterally infinite **confined** aquifer, a fully penetrating constant-rate well, and negligible well storage. The test uses `S = 0.001`, distinct from WTF's unconfined `Sy = 0.1`.
- **`safe_yield`** reports a **simplified extraction/recharge ratio screening label**, not a sustainable-yield determination. The assumed **160 mm/year basin-average extraction** is independent of the pumping test, and uniform extrapolation of one well's recharge over **35,000 km²** is an assumption. The screening assessment does not use pumping-test T/S; `area_km2` does not affect the ratio-based classification. Capture, natural discharge, ecological requirements, storage change, and other flows are omitted.
- **`GRACEProcessor`** calculates synthetic GWS, an unadjusted OLS trend interval, and global raw-series z-score extremes, with the qualifications below.

## Run it

Requires Python 3.10 or later, AquaScope, matplotlib, Jupyter, and their dependencies. For a local environment:

```bash
pip install -e .
pip install matplotlib jupyter
jupyter notebook 09_groundwater_recharge.ipynb
```

Download `09_groundwater_recharge.ipynb` into the working directory before starting Jupyter, then select **Restart & Run All**. When working from the source checkout, install that version of AquaScope to match the tutorial. Colab/Binder may require additional dependency installation and configuration; unchanged execution on those services has **not** been verified.

The notebook now generates `well_level.csv` automatically and runs matching CLI analyses for WTF recharge and Theis. The CLI must come from the corrected development checkout; the published package may not yet include this fix. The notebook explicitly supplies `Sy = 0.1` and `Q = 2000` instead of relying on different CLI defaults. Regression tests have been added but still need to run against the full repository.

## Verified numerical results and limitations

The fixed-seed Python example produces the following approximate values:

| Step | Quantity | Result | Synthetic input / interpretation |
|---|---|---|---|
| Recharge (WTF) | Positive-rise recharge estimate | 146.4016 mm/year | Gross-pulse recharge ≈ 150.10 mm/year over the same record; no recession correction |
| Pumping test | Drawdown after 1 day | 1.5044 m | Idealized confined aquifer, Q = 2000 m³/day |
| Pumping test | Estimated transmissivity | 496.53 m²/day | Imposed T = 500 m²/day |
| Pumping test | Estimated storativity | 0.001022 | Imposed S = 0.001, not Sy = 0.1 |
| Extraction/recharge screening | Ratio | 1.0929 | Helper's threshold label is **not** proof of unsustainability |
| GRACE-like GWS | Linear storage trend | −10.1484 mm/year | Imposed TWS trend = −10 mm/year |
| GRACE-like GWS | Formal 95% OLS slope interval | [−10.6673, −9.6295] mm/year | Unadjusted for seasonal/serial dependence and component uncertainty |
| GRACE-like GWS | Volume trend | −0.3552 km³/year | Assumed area = 35,000 km² |
| GRACE-like GWS | Global raw-series z-score extremes | 3 months | 2006-03, 2006-04, 2025-09; not deseasonalized anomalies |

### Why the WTF result differs from the imposed pulses

The noiseless synthetic signal adds **15 × 0.5 = 7.5 m** of gross recharge pulses. During the **45 pulse days**, a simultaneous recession of `1.5/365 m/day` reduces the positive changes summed by the helper to `7.5 − 45 × (1.5/365) = 7.31506849 m`. With `Sy = 0.1` and the observed duration, this yields **146.4016 mm/year**, rather than the gross-pulse equivalent of approximately **150.10 mm/year**. The difference is caused by **uncorrected recession**, not measurement noise. See [USGS WTF limitations](https://water.usgs.gov/ogw/gwrp/methods/wtf/issues_limititations.html).

### Interpreting the screening and GRACE statistics

The extraction/recharge ratio compares two separately assumed basin-average depths and omits capture, natural discharge, ecological needs, storage change, and other flows. It cannot alone establish sustainable yield; see [USGS on groundwater budgets](https://pubs.usgs.gov/circ/circ1186/html/gw_dev.html).

`anomaly_detection` uses the mean and standard deviation of the **raw series**, which contains both a trend and an annual cycle. The three flagged months are therefore global raw-series z-score extremes, **not** deviations from a seasonally adjusted baseline; even the noise-free trend-plus-seasonal signal produces flags. Similarly, `depletion_rate` fits a straight line with the usual OLS slope standard error. The residuals retain a strong seasonal cycle (lag-1 correlation approximately **0.83**), so its formal 95% interval is **not** a validated uncertainty interval accounting for serial correlation or GRACE/component errors.

The notebook draws three figures: synthetic water level, pumping-test drawdown curves, and synthetic groundwater storage with its linear trend and raw-series flags.

## Reproducing recharge and Theis with the CLI

Run the notebook first: its CLI section exports the synthetic daily observations to `well_level.csv` with `datetime` and `water_level` columns. Install AquaScope from the **modified repository checkout** so the CLI reads the actual dates, not a numeric row index.

```bash
# From the directory containing the CSV exported by the notebook:
aquascope groundwater --analysis recharge-wtf --file well_level.csv --specific-yield 0.1

# Theis is parameter-driven and does not require an input CSV:
aquascope groundwater --analysis theis --transmissivity 500 --storativity 0.001 --pumping-rate 2000 --distance 100
```

The WTF command should display approximately **146.4 mm/year**; the Theis command should display approximately **1.5044 m** at **1 day**, when executed against the corrected CLI. The notebook includes assertions comparing the CLI's printed values with the corresponding Python calculations. CLI groundwater modes do **not** reproduce the GRACE processing or the Cooper–Jacob fitting from this tutorial.
