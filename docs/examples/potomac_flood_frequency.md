# Potomac flood frequency (Bulletin 17C)

A full Bulletin 17C flood-frequency analysis on **USGS gauge 01646500** (Potomac River near Washington, DC, at the Little Falls Pump Station), validated against the FEMA Flood Insurance Study.

Runtime: ~3 minutes (cold cache). Source notebook: [`Rekin226/aquascope-demos`](https://github.com/Rekin226/aquascope-demos/tree/main/01_potomac_flood_frequency).

---

## The scenario

USGS gauge **01646500** has one of the longest continuous peak-flow records in the eastern United States. Annual peaks go back to **1930**, including the historic **March 1936 flood** (≈ 484,000 cfs). It's a textbook reference site for **Bulletin 17C flood frequency analysis**, the federal standard used by FEMA, USACE, and state DOTs to set design floods for bridges, levees, and floodplain maps.

This case fits a **Log-Pearson Type III (LP3)** distribution to the annual peak series and a **GEV** for comparison, reports 10 / 50 / 100 / 500-year flood estimates with confidence intervals, and validates the result against the FEMA Flood Insurance Study estimates for the same gauge.

---

## What this shows about AquaScope

- **`flood_analysis(method="lp3")`** runs the federal-standard LP3 fit (method-of-moments + weighted regional skew per Bulletin 17C § 5.2.4) and returns return-period estimates with variance-of-estimate confidence intervals.
- **`flood_analysis(method="gev_lmoments")`** fits the GEV alternative via L-moments. Same call signature, swap one string. L-moments are a standard estimator for GEV on annual maxima and are stable on records with historical outliers (e.g. the 1936 peak). Since 0.10.0 `method="gev"` also seeds its maximum-likelihood fit from L-moments and constrains the shape parameter, so the two agree far more closely than they used to.
- **Q-Q and P-P diagnostics** assemble directly from `FloodFreqResult.params` and `annual_max`. These are the plots reviewers expect on any flood-frequency paper.

---

## Run it

```python
from dataretrieval import nwis            # USGS's official client
from aquascope.api import flood_analysis
from aquascope.viz import qq_diagnostic_plot

# 1. Fetch the annual peak series (water years 1931–2025, n = 95)
peaks = nwis.get_record(sites="01646500", service="peaks")
annual_max = peaks["peak_va"].dropna()

# 2. Bulletin 17C LP3 fit with weighted regional skew
lp3 = flood_analysis(
    annual_max,
    method="lp3",
    return_periods=[10, 50, 100, 500],
    regional_skew=0.4,            # weighted regional skew per Bulletin 17C
    ci_level=0.90,
)

# 3. GEV via L-moments (robust comparison fit)
gev = flood_analysis(annual_max, method="gev_lmoments", return_periods=[10, 50, 100, 500])

# 4. Save results
lp3.return_levels.to_csv("outputs/return_periods.csv", index=False)
qq_diagnostic_plot(lp3).savefig("outputs/qq_diagnostic.png", dpi=150)
```

Data is fetched via the `dataretrieval` package (USGS's official Python client) because AquaScope's `USGSCollector` targets the new OGC API, which does not yet expose historical annual peaks.

---

## Verified results

All 95 annual peaks, water years 1931 to 2025:

| Return period |   LP3 (Bulletin 17C) |   LP3 90 % CI  | GEV (L-moments) |
| :-----------: | -------------------: | :------------: | --------------: |
|     10 yr     |          225,803 cfs | [200k, 254k]   |     221,373 cfs |
|     50 yr     |          353,974 cfs | [301k, 416k]   |     358,301 cfs |
|  **100 yr**   |      **417,601 cfs** | **[349k, 500k]** | **431,987 cfs** |
|    500 yr     |          589,833 cfs | [474k, 734k]   |     649,585 cfs |

The 1936 St. Patrick's Day flood (484,000 cfs) sits within the LP3 100-year 90 % confidence interval.

!!! note "Corrected"
    Earlier versions of this page reported LP3 values from 80 of the 95 peaks (443,154 cfs at 100 years). AquaScope
    grouped the peaks by calendar year, while USGS publishes one per water year, so 15 peaks that shared a calendar
    year with a larger one were dropped.

---

## Validation against FEMA

**Reference:** FEMA Flood Insurance Study, District of Columbia, Washington D.C., FIS Number 110001V000A, revised 2010-09-27 ([msc.fema.gov FIS](https://map1.msc.fema.gov/data/11/S/PDF/110001V000A.pdf) · also at [ncpc.gov](https://www.ncpc.gov/docs/DC_Flood_Insurance_Study_Pre-17th_Street_Levee.pdf)), **Table 4, page 15**: the 2005 USACE Bulletin 17B / LP3 update of the effective 1985 hydrology for gauge 01646500.

The FIS used Bulletin 17B / HEC-FFA with data through 2003 (73 annual peaks plus the 1889 historical peak), station skew 0.3, no regional weighting. The check therefore fits the same years, 1931 to 2003, and asks every LP3 value to fall within ±10 % of the FIS.

| Return period | LP3, 1931–2003 | FIS 2010 (1931–2003) | Δ % | Within ±10 % | LP3, 1931–2025 | Δ % |
| :-----------: | -------------: | -------------------: | :-: | :----------: | -------------: | :-: |
|     10 yr     |    237,939 cfs |          240,000 cfs | -0.9 % | ✅ |    225,803 cfs |  -5.9 % |
|     50 yr     |    392,727 cfs |          395,000 cfs | -0.6 % | ✅ |    353,974 cfs | -10.4 % |
|  **100 yr**   | **473,112 cfs** |     **475,000 cfs** | **-0.4 %** | ✅ | **417,601 cfs** | **-12.1 %** |
|    500 yr     |    700,244 cfs |          698,000 cfs | +0.3 % | ✅ |    589,833 cfs | -15.5 % |

**Same years: PASS. Full record: outside ±10 % at 50, 100 and 500 years.** The method reproduces the FIS. The full-record estimates are lower because the 22 peaks added since 2003 lower the fitted spread and skew, so they are an update of the FIS and not a check against it. This fit also leaves out the 1889 historical peak.

The GEV fit, over the same 1931 to 2003 peaks, is within ±10 % at 10, 50 and 100 years (-3.3 %, +1.0 %, +4.1 %) and 13.8 % above the FIS at 500 years.

---

## Outputs

In the demo case repo at [`Rekin226/aquascope-demos`](https://github.com/Rekin226/aquascope-demos/tree/main/01_potomac_flood_frequency/outputs):

- `flood_frequency_curve.png`: return level vs. return period, LP3 with 90 % CI band, GEV overlaid.
- `qq_diagnostic.png`: Q-Q and probability plots for the LP3 fit.
- `return_periods.csv`: numeric table of return period, LP3 estimate, GEV estimate, lower/upper CI.
- `annual_peaks.csv`: the cleaned annual-peak series fetched from USGS NWIS (provenance-traceable).

---

## Next steps

- **[Try it yourself](https://github.com/Rekin226/aquascope-demos/tree/main/01_potomac_flood_frequency)**: full Jupyter notebook with plots.
- **[Theory guide](../theory.md)**: equations, decision tree, and DOI references for Bulletin 17C and the GEV / LP3 / Gumbel alternatives.
- **[Methodology matrix](../methodology_matrix.md)**: when to pick LP3 vs. GEV vs. non-stationary GEV vs. EMA.
- **[`flood_analysis` API reference](../api.md#aquascope.api)**: every parameter, return type, and option.
