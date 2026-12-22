"""Bounded, offline sensitivity comparisons on the observations a study retained.

The first fork excludes UTC calendar days containing a harmonized ``suspect``
observation. Other quality categories remain in the record. This is an explicit
alternative, not a claim that a provisional or unknown observation is bad.
"""

from __future__ import annotations

import io
import math
from typing import Any, Literal


def read_csv_quality(data: bytes, *, compression: Literal["gzip"] | None = None) -> Any:
    """Read flags literally without changing date/value CSV missing-data rules."""
    import pandas as pd

    flags = pd.read_csv(
        io.BytesIO(data),
        compression=compression,
        usecols=lambda name: name in {"quality", "quality_raw"},
        keep_default_na=False,
        dtype=str,
    )
    flags["quality"] = flags["quality"].replace("", "unknown")
    return flags


def retain_quality(series: Any, timestamps: Any, quality: Any, quality_raw: Any = None) -> None:
    """Attach flags keyed by exact UTC timestamps, independently of the Series order.

    Duplicate timestamps follow the same last-reading-wins policy as the value
    conversion. Looking up each timestamp again after a slice/dropna/sort avoids
    treating an inherited positional list as if it had been sliced too.
    """
    import pandas as pd

    dates = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True, errors="coerce")).tz_localize(None)
    codes = list(quality)
    raw = list(quality_raw) if quality_raw is not None else [None] * len(codes)
    if len(dates) != len(codes) or len(raw) != len(codes):
        raise ValueError("Retained observation timestamps and quality flags must align.")
    flags = {}
    for date, code, original in zip(dates, codes, raw):
        if pd.isna(date):
            continue
        code = getattr(code, "value", code)
        flags[date.isoformat()] = {
            "quality": str(code) if pd.notna(code) else "unknown",
            "quality_raw": str(original) if pd.notna(original) and original != "" else None,
        }
    series.attrs["quality_flags"] = flags


def retained_quality(series: Any) -> dict[str, list[Any]]:
    """Quality columns aligned to these exact observations, or no invented columns."""
    import pandas as pd

    flags = series.attrs.get("quality_flags")
    if not isinstance(flags, dict):
        return {}
    dates = pd.to_datetime(series.index, utc=True).tz_localize(None)
    rows = [flags.get(date.isoformat()) or {} for date in dates]
    return {
        "quality": [row.get("quality", "unknown") for row in rows],
        "quality_raw": [row.get("quality_raw") for row in rows],
    }


def _fit(peaks: Any, return_period: float, estimator: str) -> float:
    from aquascope.hydrology.flood_frequency import fit_gev, fit_gev_lmoments, fit_lp3

    if estimator == "gev_lmoments":
        result = fit_gev_lmoments(peaks, return_periods=[return_period])
    elif estimator == "lp3":
        result = fit_lp3(peaks, return_periods=[return_period])
    elif estimator == "gev_bootstrap":
        # The same point-estimation path as the reported bootstrap fit. Its
        # bounded MLE/L-moments fallback is stated explicitly in the payload.
        result = fit_gev(peaks, return_periods=[return_period], ci_level=None)
    else:
        raise ValueError(f"Unsupported flood estimator: {estimator}")
    value = float(result.return_periods[return_period])
    if not math.isfinite(value):
        raise ValueError("The point estimate is not finite.")
    return value


def flood_quality_sensitivity(
    series: Any,
    *,
    return_period: float,
    estimator: str,
    exclude_years: list[int] | None = None,
    reported_value: float | None = None,
    reported_years: list[int] | None = None,
    reported_snapshot: str | None = None,
    unit: str = "m3/s",
) -> dict[str, Any]:
    """Refit all finite observations and the exclude-suspect-days alternative.

    Both samples reuse ``explore._annual_max`` (292 observed daily means per
    calendar year) and the ten-year FFA eligibility rule. No confidence grade
    or new scientific completeness threshold is introduced. The caller may
    require the baseline to reproduce the report before showing a change.
    """
    import numpy as np
    import pandas as pd

    from aquascope.claims import content_digest
    from aquascope.explore import MIN_YEARS_FOR_FFA, _annual_max, _clean

    out: dict[str, Any] = {
        "status": "unavailable",
        "scenario": "exclude_suspect_days",
        "rows": [],
        "return_period": return_period,
        "estimator": estimator,
        "coverage_rule": "At least 292 observed days in each included calendar year",
        "minimum_years": MIN_YEARS_FOR_FFA,
        "policy": "Exclude whole UTC calendar days containing a harmonized suspect observation; "
        "retain provisional, estimated and unknown observations on all other days.",
    }

    def unavailable(reason: str) -> dict[str, Any]:
        out["reason"] = reason
        return out

    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex) or series.empty:
        return unavailable("The stored record has no dated observations.")
    if series.index.hasnans or not series.index.is_unique:
        return unavailable("Observation timestamps must be present and unique to align the retained flags.")
    columns = retained_quality(series)
    if not columns:
        return unavailable("The stored record has no harmonized quality column.")
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    dates = pd.to_datetime(series.index, utc=True).tz_localize(None)
    frame = pd.DataFrame({"value": values, **columns}, index=dates).sort_index()
    frame = frame.loc[np.isfinite(frame["value"])]
    if frame.empty:
        return unavailable("The stored record has no finite observations.")
    known = {"approved", "provisional", "estimated", "suspect", "unknown"}
    frame["quality"] = frame["quality"].map(lambda code: code if code in known else "unknown")
    counts = frame["quality"].value_counts()
    out["quality_counts"] = {str(code): int(n) for code, n in counts.items()}
    if set(counts.index) <= {"unknown"}:
        return unavailable("All retained quality codes are unknown; no quality-based alternative can be identified.")
    out["quality_digest"] = content_digest(
        {
            "observations": [
                [t.isoformat(), float(row.value), row.quality, None if pd.isna(row.quality_raw) else row.quality_raw]
                for t, row in frame.iterrows()
            ],
        }
    )
    if reported_snapshot:
        reproduced = content_digest(
            {
                "variable": "discharge",
                "unit": unit,
                "observations": [[t.isoformat(), float(v)] for t, v in frame["value"].items()],
            }
        )
        if reproduced != reported_snapshot:
            return unavailable("The stored observations do not reproduce the report's numeric data snapshot.")
    suspect_days = pd.DatetimeIndex(frame.index[frame["quality"] == "suspect"]).normalize().unique()
    keep = ~frame.index.normalize().isin(suspect_days)
    retained = frame.loc[keep]
    out.update(
        {
            "excluded_days": int(len(suspect_days)),
            "excluded_observations": int((~keep).sum()),
            "retained_quality_counts": {str(code): int(n) for code, n in retained["quality"].value_counts().items()},
            "excluded_raw_flags": sorted(set(frame.loc[~keep, "quality_raw"].dropna().astype(str))),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "exclude_years": sorted(set(exclude_years or [])),
        }
    )
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    samples = [_annual_max(frame["value"]), _annual_max(retained["value"]) if len(retained) else empty]
    samples = [sample.loc[~sample.index.year.isin(exclude_years or [])] for sample in samples]
    if estimator == "lp3":
        samples = [sample.loc[sample > 0] for sample in samples]
    years = [[int(y) for y in sample.index.year] for sample in samples]
    out["years_lost_after_exclusion"] = sorted(set(years[0]) - set(years[1]))
    out["sample_years"] = {"all": years[0], "exclude_suspect_days": years[1]}
    if reported_years is not None and years[0] != sorted(reported_years):
        return unavailable("The stored record does not reproduce the report's fitted calendar years.")
    if any(len(sample) < MIN_YEARS_FOR_FFA for sample in samples):
        return unavailable("Both samples need at least ten eligible calendar years after coverage and exclusions.")
    try:
        values_at_t = [_fit(sample, return_period, estimator) for sample in samples]
    except (ValueError, TypeError, ArithmeticError) as exc:
        return unavailable(f"The same point estimator could not fit both samples: {exc}")
    if reported_value is not None and _clean(values_at_t[0]) != _clean(float(reported_value)):
        return unavailable("The baseline point estimate does not reproduce the reported value at its stored precision.")
    out["point_estimator"] = "gev_mle_with_lmoments_fallback" if estimator == "gev_bootstrap" else estimator
    for label, value, used in zip(("All finite observations", "Exclude suspect days"), values_at_t, years):
        out["rows"].append(
            {
                "case": label,
                "value": value,
                "n": len(used),
                "years": used,
                "change_pct": (value / values_at_t[0] - 1) * 100 if values_at_t[0] else None,
                "basis": f"{out['point_estimator']} refit; {out['coverage_rule']}",
            }
        )
    out["status"] = "available"
    return out
