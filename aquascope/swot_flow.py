"""Same-day association of SWOT river levels and an identified daily flow record (#788).

This is a screening comparison, not a rating curve or a validation of model skill.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

MIN_PAIRS = 10  # AquaScope display policy, not a statistical significance threshold.
QUALITY_REFERENCE = "https://podaac.github.io/tutorials/notebooks/datasets/SWOT_quality_flag_demo.html"


def compare_stage_flow(
    swot: dict[str, Any],
    discharge: pd.Series,
    *,
    flow_unit: str,
    min_pairs: int = MIN_PAIRS,
    quality_flags: tuple[int, ...] = (0,),
    start_time: str | None = None,
    end_time: str | None = None,
) -> dict[str, Any]:
    """Pair a ``swot_observations`` Reach response with daily flow on exact UTC dates.

    Naive flow dates mean UTC. The flow record must contain at most one value per
    UTC date; subdaily flow must be aggregated by its owner first. Missing days
    are not interpolated. Multiple selected SWOT passes on a day get equal-weight
    mean elevation and contribute one pair, with their times and raw flags kept.

    The default keeps only ``reach_q=0`` (good). This is AquaScope's conservative
    policy; callers can explicitly include 1 (suspect) or 2 (degraded). Provider
    flag 3 (bad), unknown flags and missing flags are never used. This function
    must not be used with PriorLake ``quality_f``. Elevation must be in metres
    and discharge in m3/s. Negative elevations and zero discharge are valid.

    Pearson r describes the association of paired-window mean-centred deviations.
    No seasonal cycle or trend is removed, no p-value is estimated, and a high
    r does not establish accuracy, causality or a stage-to-discharge conversion.
    ``min_pairs`` is an explicit configurable display policy (at least three).
    """
    if swot.get("feature") != "Reach" or not re.fullmatch(r"\d{11}", str(swot.get("feature_id", ""))):
        raise ValueError("Comparison requires a Hydrocron Reach response, not PriorLake quality flags")
    observations = swot["observations"]
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, int) or min_pairs < 3:
        raise ValueError("min_pairs must be an integer of at least three paired days")
    if not quality_flags or any(type(flag) is not int or flag not in (0, 1, 2) for flag in quality_flags):
        raise ValueError("quality_flags must explicitly select Reach flags from 0, 1 and 2")
    if flow_unit != "m3/s":
        raise ValueError("The daily discharge record must be in m3/s")
    start = pd.to_datetime(start_time, utc=True) if start_time is not None else None
    end = pd.to_datetime(end_time, utc=True) if end_time is not None else None
    if (start is not None and pd.isna(start)) or (end is not None and pd.isna(end)):
        raise ValueError("Comparison window dates must be valid")
    if start is not None and end is not None and start > end:
        raise ValueError("Comparison start must not follow its end")
    if not isinstance(discharge.index, pd.DatetimeIndex):
        raise ValueError("The daily discharge record needs a DatetimeIndex")
    dates = pd.to_datetime(discharge.index, utc=True).normalize()
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("The flow record must have one valid observation per UTC date")
    values = pd.to_numeric(discharge, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    flow = pd.Series(values, index=dates)
    flow = flow[np.isfinite(flow) & (flow >= 0)]

    by_day: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    counts: Counter[str] = Counter()
    selected = sorted(set(quality_flags))
    for row in observations:
        raw_flag = row.get("quality_flag")
        counts[str(raw_flag)] += 1
        # JSON transports integer flags as strings too; do not treat a boolean as flag 0/1.
        flag = str(raw_flag) if not isinstance(raw_flag, bool) else "invalid"
        if flag not in {str(f) for f in selected}:
            continue
        if not isinstance(row.get("time"), str):
            continue
        time = pd.to_datetime(row["time"], utc=True, errors="coerce")
        level = row.get("wse")
        if pd.isna(time) or isinstance(level, bool) or level is None:
            continue
        try:
            level = float(level)
        except (ValueError, TypeError):
            continue
        if not np.isfinite(level) or level == -999999999999:
            continue
        if (start is not None and time < start) or (end is not None and time > end):
            continue
        if not isinstance(row.get("units"), dict) or row["units"].get("wse") != "m":
            raise ValueError("Selected SWOT river elevations must be in metres (m)")
        day = time.normalize()
        by_day.setdefault(day, []).append({"time": time.isoformat(), "wse": level, "quality_flag": raw_flag})

    pairs = []
    for day, passes in sorted(by_day.items()):
        if day in flow.index:
            pairs.append(
                {
                    "date": day.date().isoformat(),
                    "wse_m": float(np.mean([p["wse"] for p in passes])),
                    "flow_m3_s": float(flow.loc[day]),
                    "passes": sorted(passes, key=lambda p: p["time"]),
                }
            )
    result: dict[str, Any] = {
        "status": "insufficient_pairs",
        "n_pairs": len(pairs),
        "min_pairs": min_pairs,
        "pearson_r": None,
        "first_date": pairs[0]["date"] if pairs else None,
        "last_date": pairs[-1]["date"] if pairs else None,
        "quality_flags": selected,
        "quality_field": "reach_q",
        "quality_counts": dict(sorted(counts.items())),
        "pairs": pairs,
        "feature": "Reach",
        "sword_id": str(swot["feature_id"]),
        "swot_url": swot.get("url"),
        "flow_record_window": {
            "start": flow.index.min().date().isoformat() if len(flow) else None,
            "end": flow.index.max().date().isoformat() if len(flow) else None,
        },
        "window": {
            "start": start.isoformat() if start is not None else None,
            "end": end.isoformat() if end is not None else None,
        },
        "selected_passes": sum(len(p["passes"]) for p in pairs),
        "selected_quality_counts": dict(
            sorted(Counter(str(p["quality_flag"]) for pair in pairs for p in pair["passes"]).items())
        ),
        "units": {"wse": "m", "flow": "m3/s"},
        "quality_reference": QUALITY_REFERENCE,
        "method": "Pearson correlation of mean-centred values on paired UTC dates; no seasonal/trend adjustment",
    }
    if len(pairs) < min_pairs:
        return result
    stage = np.array([p["wse_m"] for p in pairs])
    flux = np.array([p["flow_m3_s"] for p in pairs])
    if np.ptp(stage) == 0 or np.ptp(flux) == 0:
        return {**result, "status": "constant_series"}
    correlation = float(np.corrcoef(stage, flux)[0, 1])
    if not np.isfinite(correlation):
        return {**result, "status": "undefined_correlation"}
    return {**result, "status": "ok", "pearson_r": correlation}
