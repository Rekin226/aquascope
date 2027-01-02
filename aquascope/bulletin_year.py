"""The observed year: the state of the rivers over a whole calendar year, from gauges (#895).

The annual edition of the monthly bulletin (:mod:`aquascope.bulletin`, #523). Each Archive gauge's mean flow over
the year is ranked against its own other years, with the same mid-rank percentile and the same five HydroSOS
classes, and rolled up per country and per river basin:

* a year counts when it has at least :data:`MIN_YEAR_DAYS` days of data, and so does every year it is compared
  with; a gauge needs :data:`bulletin.MIN_YEARS <aquascope.bulletin.MIN_YEARS>` such other years, or it is left
  out and counted;
* each classed gauge also gets the year's highest-flow day (the date and the daily mean, m3/s) and its longest
  low-flow spell: the most consecutive days below the gauge's own 10th percentile of daily flow in its other years
  (a missing day ends a spell);
* the shares sit next to WMO's latest State of Global Water Resources (:data:`WMO_REFERENCE`), which are modelled
  shares of basin area, with both methods named;
* the coverage says which countries the gauges are in, so the shares are never read as global ones.

Every number is computed by code and the text is written from them by rules, never by a model. The files go to
``bulletins/<YYYY>/`` next to the monthly folders, and ``bulletins/index.json`` lists the years under ``years``
without touching the months the Explorer reads:

    python -m aquascope.bulletin build --archive DIR --out DIR --year 2026
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from aquascope import bulletin as mb

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_YEAR_DAYS",
    "WMO_REFERENCE",
    "annual_document",
    "annual_means",
    "build_annual",
    "compute_annual",
    "gauge_facts",
    "longest_run_below",
    "parse_year",
    "read_year",
    "render_annual",
    "update_index_year",
    "write_annual",
]

#: Days of data a year needs before its mean is used, in the year reported and in every year it is compared with.
MIN_YEAR_DAYS = 330
#: The low-flow threshold: this quantile of the gauge's daily flow in its other years.
LOW_FLOW_QUANTILE = 0.10
#: How many gauges the longest-spell list names.
SPELL_N = mb.NOTABLE_N

#: WMO's latest annual statement on river discharge, for the side by side. Shares of global basin area, from 13
#: global hydrological models driven by observed weather, against 1991-2020, basins larger than 10,000 km2.
WMO_REFERENCE: dict[str, Any] = {
    "year": 2025,
    "below": 36,
    "normal": 36,
    "above": 21,
    "no_data": 7,
    "basis": "share of global basin area, modelled (13 global hydrological models driven by observed weather), "
             "against 1991-2020",
    "citation": "WMO (2026). State of Global Water Resources 2025 (WMO-No. 1402), released 17 September 2026.",
}

REASONS = {
    "no_days": "no day of data in the year",
    "few_days": f"fewer than {MIN_YEAR_DAYS} days of data in the year",
    "short_record": f"fewer than {mb.MIN_YEARS} other years with {MIN_YEAR_DAYS} days",
}

METHOD = {
    "name": "Annual flow against the gauge's other years (HydroSOS-style status)",
    "text": f"Each gauge's mean daily flow over the calendar year (at least {MIN_YEAR_DAYS} days of data) ranked "
    f"against every other year of its record that also has {MIN_YEAR_DAYS} days (mid-rank percentile), then classed "
    "as the USGS National Water Dashboard and WMO HydroSOS do: much below normal (under 10), below (10 to 24), "
    f"normal (25 to 75), above (76 to 90), much above (over 90). A gauge needs at least {mb.MIN_YEARS} such other "
    "years. A new record is an annual mean above (or below) every other year's. The highest-flow day is the "
    "largest daily mean of the year. A low-flow spell is a run of consecutive days below the gauge's own 10th "
    "percentile of daily flow in its other years (approximated with a t-digest); a missing day ends it, and a river "
    "that is dry more than a tenth of the time has none by this rule. Basins are BasinATLAS river basins (the "
    "level-12 sub-basin at the outlet). The shares are shares of gauges, each gauge counted once: not of area, "
    "and not of the world.",
    "citation": "WMO (2022). Hydrological Status and Outlook System (HydroSOS) implementation plan; USGS National "
    "Water Dashboard, streamflow percentile classes; " + WMO_REFERENCE["citation"],
}

STATUS_COLUMNS = ["source", "station_id", "year", "value", "n_days", "percentile", "class", "n_years", "median",
                  "ratio", "record", "country", "basin_id", "peak_date", "peak_value", "low_flow_threshold",
                  "spell_days", "spell_start", "spell_end"]


# ── years ───────────────────────────────────────────────────────────────────


def parse_year(year: Any = None, *, today: Any = None) -> int:
    """``"2026"`` (or ``2026``, or a date) as ``2026``; None is the last full calendar year (UTC)."""
    if year is None or year == "":
        t = today if isinstance(today, date) else (date.fromisoformat(str(today)[:10]) if today else mb._today())
        return t.year - 1
    if isinstance(year, (date, datetime)):
        return year.year
    text = str(year).strip()
    if len(text) != 4 or not text.isdigit():
        raise ValueError(f"not a year: {year!r} (use YYYY)")
    return int(text)


# ── the numbers ─────────────────────────────────────────────────────────────


def _daily(frame: Any) -> Any:
    """One value per gauge and day (the mean of any duplicates), from ``source, station_id, date, value``."""
    import pandas as pd

    df = frame[["source", "station_id", "date", "value"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    return df.groupby(["source", "station_id", "date"], sort=True)["value"].mean().reset_index()


def annual_means(frame: Any) -> Any:
    """Per gauge and calendar year, the mean daily flow and the day count from a daily frame with ``source``,
    ``station_id``, ``date`` and ``value`` (m3/s). Returns ``source, station_id, year, mean, n_days``."""
    import pandas as pd

    cols = ["source", "station_id", "year", "mean", "n_days"]
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=cols)
    d = _daily(frame)
    if d.empty:
        return pd.DataFrame(columns=cols)
    d["year"] = d["date"].dt.year
    out = d.groupby(["source", "station_id", "year"], sort=True)["value"].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"count": "n_days"})[cols]


def longest_run_below(dates: Any, values: Any, threshold: float | None) -> dict[str, Any]:
    """The longest run of consecutive calendar days with a value strictly below ``threshold``.

    Returns ``days`` (0 when there is none) and the run's ``start`` and ``end`` (ISO dates, None when there is
    none). A missing day ends a run; of two runs of the same length the first is kept.
    """
    import pandas as pd

    none = {"days": 0, "start": None, "end": None}
    if threshold is None or not len(dates):
        return none
    s = pd.Series(list(values), index=pd.to_datetime(list(dates))).sort_index()
    days = [d.date() for d in s.index]
    best, best_at, run_len, run_at = 0, 0, 0, 0
    for i, v in enumerate(s.tolist()):
        below = v is not None and float(v) < float(threshold)
        if below and run_len and (days[i] - days[i - 1]).days == 1:
            run_len += 1
        elif below:
            run_at, run_len = i, 1
        else:
            run_len = 0
        if run_len > best:
            best, best_at = run_len, run_at
    if not best:
        return none
    return {"days": int(best), "start": days[best_at].isoformat(), "end": days[best_at + best - 1].isoformat()}


def gauge_facts(year_daily: Any, thresholds: dict[tuple[str, str], float] | None = None) -> dict[tuple[str, str],
                                                                                                    dict[str, Any]]:
    """Per gauge, the year's highest-flow day and longest low-flow spell.

    ``year_daily`` holds the year's days (``source, station_id, date, value``); ``thresholds`` maps a gauge to its
    low-flow threshold (the 10th percentile of its daily flow in other years). A gauge with no threshold gets a
    peak but no spell.
    """
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if year_daily is None or len(year_daily) == 0:
        return out
    thr = thresholds or {}
    d = _daily(year_daily)
    for (src, sid), g in d.groupby(["source", "station_id"], sort=True):
        key = (str(src), str(sid))
        i = g["value"].to_numpy().argmax()
        t = thr.get(key)
        # Compare at full precision: rounding p10 can turn equality into a low-flow spell.
        if t is not None and not math.isfinite(t):
            t = None
        spell = longest_run_below(g["date"].tolist(), g["value"].tolist(), t)
        out[key] = {"peak_date": g["date"].iloc[i].date().isoformat(), "peak_value": mb._num(g["value"].iloc[i]),
                    "low_flow_threshold": mb._num(t), "spell_days": spell["days"], "spell_start": spell["start"],
                    "spell_end": spell["end"]}
    return out


def _skew(countries: list[dict[str, Any]], n: int) -> dict[str, Any]:
    """Which countries hold the classed gauges: the top ones with their share, and how many there are."""
    top = [{"country": c["country"], "name": c["name"], "n": c["n"], "share": mb._pct(c["n"], n)}
           for c in countries if c.get("country")][:4]
    return {"n_countries": len([c for c in countries if c.get("country")]), "top": top,
            "top_share": mb._pct(sum(c["n"] for c in top), n)}


def _coverage_line(b: dict[str, Any]) -> str:
    n = int(b["coverage"]["classed"])
    sk = b["coverage"].get("countries") or {}
    if not n:
        return ""
    unknown = n - sum(c["n"] for c in b["countries"])
    if not sk.get("top"):
        return "The country is unknown for every classed gauge."
    names = [f"{mb._country_phrase(c)} ({c['share']} %)" for c in sk["top"]]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    many = mb._plural(int(sk["n_countries"]), "country", "countries")
    missing = f" The country is unknown for {mb._plural(unknown, 'gauge')}." if unknown else ""
    return (f"The bulletin covers {many}. The largest shares of the {n:,} classed gauges come from {listed}.{missing} "
            "These are shares of gauges, not global shares of river basin area.")


def _spells(rows: list[dict[str, Any]], n: int = SPELL_N) -> list[dict[str, Any]]:
    big = [r for r in rows if (r.get("spell_days") or 0) > 0 and (r.get("median") or 0.0) >= mb.MIN_USUAL_CMS]
    big.sort(key=lambda r: (-int(r["spell_days"]), str(r.get("spell_start") or ""), r["source"], r["station_id"]))
    keep = ("source", "station_id", "name", "river", "country", "spell_days", "spell_start", "spell_end",
            "low_flow_threshold", "median", "class", "label")
    return [{k: r.get(k) for k in keep} for r in big[:n]]


def _wmo_rows(b: dict[str, Any]) -> list[dict[str, Any]]:
    c, n = b["counts"], int(b["coverage"]["classed"])
    ours = {"below": mb._pct(c["much_below"] + c["below"], n), "normal": mb._pct(c["normal"], n),
            "above": mb._pct(c["above"] + c["much_above"], n)}
    return [{"class": k, "label": lab, "observed": ours[k], "wmo": WMO_REFERENCE[k]}
            for k, lab in (("below", "Below or much below normal"), ("normal", "Normal"),
                           ("above", "Above or much above normal"))]


def summary_text(b: dict[str, Any]) -> str:
    """The annual bulletin's summary paragraph, written from its numbers by rules (no model)."""
    y = b["year"]
    n = int(b["coverage"]["classed"])
    if n == 0:
        return (f"No gauge had {MIN_YEAR_DAYS} days of flow in {y} and {mb.MIN_YEARS} other years to compare with, "
                "so this bulletin classes none.")
    countries = [c for c in b["countries"] if c.get("country")]
    where = (f" in {mb._plural(len(countries), 'country', 'countries')}" if len(countries) > 1
             else f" in {mb._country_phrase(countries[0])}" if countries else "")
    if sum(c["n"] for c in countries) != n:
        where = ""
    c = b["counts"]
    low, mid, high = c["much_below"] + c["below"], c["normal"], c["above"] + c["much_above"]
    parts = [f"In {y}, {mb._plural(n, 'gauge')}{where} had at least {MIN_YEAR_DAYS} days of flow and "
             f"{mb.MIN_YEARS} or more other years to compare with."]
    parts.append(f"The year's mean flow was normal at {mb._pct(mid, n)} % of them, below or much below normal at "
                 f"{mb._pct(low, n)} % and above or much above normal at {mb._pct(high, n)} %.")
    big = [c for c in countries if c["n"] >= mb.MIN_COUNTRY_GAUGES and c.get("median_percentile") is not None]
    big.sort(key=lambda c: c["median_percentile"])
    # Only single out countries if both extremes are unique.
    if (len(big) >= 2 and big[0]["median_percentile"] < big[1]["median_percentile"]
            and big[-2]["median_percentile"] < big[-1]["median_percentile"]):
        dry, wet = big[0], big[-1]
        parts.append(f"{mb._country_phrase(dry, start=True)} was the driest, its median gauge at the "
                     f"{mb._ordinal(int(round(dry['median_percentile'])))} percentile ({dry['median_label']}); "
                     f"{mb._country_phrase(wet)} the wettest, at the "
                     f"{mb._ordinal(int(round(wet['median_percentile'])))} ({wet['median_label']}).")
    nt = b["notable"]
    hi, lo = nt["n_record_high"], nt["n_record_low"]
    if hi == 0 and lo == 0:
        parts.append("No gauge set a new annual high or low.")
    else:
        bits = []

        def own(k: int) -> str:
            return "its" if k == 1 else "their"

        if lo:
            bits.append(f"{mb._plural(lo, 'gauge')} had {own(lo)} lowest year on record")
        if hi:
            bits.append(f"{mb._plural(hi, 'gauge')} {own(hi)} highest" if lo
                        else f"{mb._plural(hi, 'gauge')} had {own(hi)} highest year on record")
        parts.append(" and ".join(bits) + ".")
    sp = nt.get("longest_low_flow") or []
    if sp:
        r = sp[0]
        parts.append(f"The longest low-flow spell among sizeable rivers was {r['spell_days']:,} days, at "
                     f"{mb._gauge_name(r)} ({mb.country_name(r.get('country'))}), from {r['spell_start']} to "
                     f"{r['spell_end']}.")
    return " ".join(parts)


def _headline(b: dict[str, Any]) -> str:
    n = b["coverage"]["classed"]
    if not n:
        return f"{b['label']}: no gauge could be classed."
    c = b["counts"]
    low, high = c["much_below"] + c["below"], c["above"] + c["much_above"]
    return (f"{b['label']}: {mb._pct(low, n)} % of {n:,} gauges below normal, {mb._pct(c['normal'], n)} % normal, "
            f"{mb._pct(high, n)} % above.")


def compute_annual(means: Any, year: Any, *, facts: dict[tuple[str, str], dict[str, Any]] | None = None,
                   catalog: list[dict[str, Any]] | None = None, basins: dict[tuple[str, str], int] | None = None,
                   areas: dict[tuple[str, str], float] | None = None, considered: list[tuple[str, str]] | None = None,
                   left_out_sources: dict[str, int] | None = None, made: str | None = None) -> dict[str, Any]:
    """Assemble the annual bulletin from annual means (:func:`annual_means`, any number of sources).

    ``facts`` are the per-gauge peak and spell (:func:`gauge_facts`); the other arguments are those of
    :func:`aquascope.bulletin.compute_bulletin`.
    """
    from aquascope.nownext import STATUS_CLASSES

    y = parse_year(year)
    groups = mb._group_rows(means)
    looked = list(dict.fromkeys(considered or []))
    seen = set(looked)
    looked += [k for k in groups if k not in seen]
    cat = {(str(r.get("source")), str(r.get("station_id"))): r for r in (catalog or [])}
    basins = basins or {}
    facts = facts or {}
    rows: list[dict[str, Any]] = []
    excluded = {k: 0 for k in REASONS}
    by_source: dict[str, dict[str, int]] = {}
    for src, sid in looked:
        bs = by_source.setdefault(src, {"considered": 0, "classed": 0})
        bs["considered"] += 1
        ys, vs, ns = groups.get((src, sid), ([], [], []))
        st = mb.classify_station(ys, vs, ns, y, min_days=MIN_YEAR_DAYS)
        if "reason" in st:
            excluded[st["reason"]] += 1
            continue
        bs["classed"] += 1
        c = cat.get((src, sid), {})
        f = facts.get((src, sid), {})
        row = {"source": src, "station_id": sid, "name": c.get("name") or None, "river": c.get("river") or None,
               "country": (str(c.get("country")).upper() if c.get("country") else None),
               "latitude": mb._num(c.get("latitude"), 5), "longitude": mb._num(c.get("longitude"), 5),
               "basin_id": int(basins[(src, sid)]) if basins.get((src, sid)) else None, **st,
               "peak_date": f.get("peak_date"), "peak_value": f.get("peak_value"),
               "low_flow_threshold": f.get("low_flow_threshold"), "spell_days": f.get("spell_days"),
               "spell_start": f.get("spell_start"), "spell_end": f.get("spell_end")}
        rows.append(row)
    rows.sort(key=lambda r: (r["source"], r["station_id"]))
    countries = mb._rollup(rows, "country")
    for c in countries:
        c["name"] = mb.country_name(c["country"])
    basin_rows = [b for b in mb._rollup(rows, "basin_id") if b["n"] >= mb.MIN_BASIN_GAUGES]
    by_basin: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("basin_id"):
            by_basin.setdefault(r["basin_id"], []).append(r)
    area = areas or {}
    for br in basin_rows:
        members = by_basin.get(br["basin_id"], [])
        top = max(members, key=lambda r: (r.get("median") or 0.0, area.get((r["source"], r["station_id"])) or 0.0))
        br["label"] = str(top.get("river") or mb._gauge_name(top))
        br["largest_gauge"] = f"{top['source']}/{top['station_id']}"
        br["countries"] = [mb.country_name(x) for x in sorted({str(r["country"]) for r in members
                                                                if r.get("country")})]
    counts = mb._counts(rows)
    n = len(rows)
    left = dict(left_out_sources or {})
    notable = mb._notable(rows)
    notable["longest_low_flow"] = _spells(rows)
    b: dict[str, Any] = {
        "period": "year", "year": str(y), "key": str(y), "label": str(y), "title": "The observed year",
        "variable": mb.VARIABLE, "unit": "m3/s",
        "made": made or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_year_days": MIN_YEAR_DAYS, "min_years": mb.MIN_YEARS, "low_flow_quantile": LOW_FLOW_QUANTILE,
        "method": METHOD,
        "classes": [{"id": c["id"], "label": c["label"], "low": c["low"], "high": c["high"],
                     "colour": mb.CLASS_COLOURS[c["id"]]} for c in STATUS_CLASSES],
        "counts": counts, "shares": {k: mb._pct(v, n) for k, v in counts.items()},
        "coverage": {"considered": len(looked), "classed": n, "excluded": excluded,
                     "excluded_text": dict(REASONS), "by_source": by_source, "left_out_sources": left,
                     "top_up": {}, "countries": _skew(countries, n)},
        "countries": countries, "basins": basin_rows, "notable": notable, "gauges": rows,
        "wmo": {**WMO_REFERENCE}, "credits": mb._credits(sorted(by_source), left),
    }
    b["wmo"]["rows"] = _wmo_rows(b) if n else []
    b["coverage"]["line"] = _coverage_line(b)
    b["summary"] = summary_text(b)
    b["headline"] = _headline(b)
    return b


# ── reading the Archive ─────────────────────────────────────────────────────


def read_year(path: Any, source: str, year: int) -> tuple[Any, Any, dict[tuple[str, str], float], Any]:
    """From one discharge bundle: the annual means of every year (``source, station_id, year, mean, n_days``), the
    days of ``year`` (``source, station_id, date, value``), each gauge's low-flow threshold (the
    :data:`LOW_FLOW_QUANTILE` of its daily flow in the other years) and each gauge's last day
    (``source, station_id, last``). Aggregates with pyarrow, so a bundle of tens of millions of rows never becomes
    a pandas frame whole."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["station_id", "date", "value"])
    t = t.set_column(t.schema.get_field_index("date"), "date", pc.cast(t["date"], pa.date32()))
    t = t.set_column(t.schema.get_field_index("value"), "value", pc.cast(t["value"], pa.float64()))
    t = t.filter(pc.is_valid(t["value"]))
    last = t.group_by("station_id").aggregate([("date", "max")]).to_pandas()
    last = last.rename(columns={"date_max": "last"})
    last["last"] = pd.to_datetime(last["last"])
    last.insert(0, "source", source)
    day = t.group_by(["station_id", "date"]).aggregate([("value", "mean")])
    day = day.append_column("year", pc.year(day["date"]))
    ann = day.group_by(["station_id", "year"]).aggregate([("value_mean", "mean"), ("value_mean", "count")])
    means = ann.to_pandas().rename(columns={"value_mean_mean": "mean", "value_mean_count": "n_days"})
    means.insert(0, "source", source)
    means = means[["source", "station_id", "year", "mean", "n_days"]].sort_values(["station_id", "year"])
    other = day.filter(pc.not_equal(day["year"], int(year)))
    q = other.group_by("station_id").aggregate([("value_mean", "tdigest",
                                                 pc.TDigestOptions(q=LOW_FLOW_QUANTILE))])
    thresholds: dict[tuple[str, str], float] = {}
    for sid, vals in zip(q["station_id"].to_pylist(), q["value_mean_tdigest"].to_pylist()):
        v = vals[0] if vals else None
        if v is not None and math.isfinite(v):
            thresholds[(source, str(sid))] = v
    this = day.filter(pc.equal(day["year"], int(year))).to_pandas(date_as_object=False)
    this = this.rename(columns={"value_mean": "value"})[["station_id", "date", "value"]]
    this.insert(0, "source", source)
    return means.reset_index(drop=True), this, thresholds, last


def build_annual(year: Any = None, sources: list[str] | None = None, *, archive: str | Path | None = None,
                 max_items: int | None = None, today: Any = None) -> dict[str, Any]:
    """Build the year's bulletin from the Archive's discharge bundles (a local copy, ``archive``, or the published
    files), as :func:`aquascope.bulletin.build_bulletin` does for a month. The mirror only: no agency top-up, so a
    gauge whose last weeks are not mirrored yet still counts when it has :data:`MIN_YEAR_DAYS` days.
    ``max_items`` keeps only the first N gauges, for a smoke run."""
    import pandas as pd

    t = today if isinstance(today, date) else (date.fromisoformat(str(today)[:10]) if today else mb._today())
    y = parse_year(year, today=t)
    if date(y, 12, 31) >= t:
        raise ValueError(f"{y} is not over yet; an annual bulletin is for a finished year")
    root = Path(archive) if archive else None
    use, left = mb._bulletin_sources(sources, root)
    means_parts, day_parts, lasts = [], [], []
    thresholds: dict[tuple[str, str], float] = {}
    left_counts: dict[str, int] = {}
    for src in use + left:
        path = mb._bundle_file(src, root)
        if path is None:
            continue
        means, this, thr, last = read_year(path, src, y)
        if src in left:
            left_counts[src] = int(len(last))
            continue
        means_parts.append(means)
        day_parts.append(this)
        lasts.append(last)
        thresholds.update(thr)
    means = pd.concat(means_parts, ignore_index=True) if means_parts else pd.DataFrame(
        columns=["source", "station_id", "year", "mean", "n_days"])
    days = pd.concat(day_parts, ignore_index=True) if day_parts else pd.DataFrame(
        columns=["source", "station_id", "date", "value"])
    last = pd.concat(lasts, ignore_index=True) if lasts else pd.DataFrame(columns=["source", "station_id", "last"])
    if max_items:
        keep = last.sort_values(["source", "station_id"]).groupby("source").head(max(1, max_items // max(1, len(use))))
        last = keep.head(max_items)
        pick = last[["source", "station_id"]]
        means = means.merge(pick, on=["source", "station_id"])
        days = days.merge(pick, on=["source", "station_id"])
    facts = gauge_facts(days, thresholds)
    basins, areas = mb._basin_ids(root)
    considered = [(str(r.source), str(r.station_id)) for r in last.itertuples(index=False)]
    b = compute_annual(means, y, facts=facts, catalog=mb._catalog_rows(root), basins=basins, areas=areas,
                       considered=considered, left_out_sources=left_counts)
    b["origin"] = "built"
    b["smoke"] = bool(max_items)
    return b


# ── the document ────────────────────────────────────────────────────────────


def annual_document(b: dict[str, Any], *, figure: bytes | None = None, outside: int = 0) -> Any:
    """The annual bulletin as a Studio :class:`~aquascope.studio.document.Document` (render with ``render_html``
    or ``render_markdown``). ``figure`` is the map PNG (:func:`aquascope.bulletin.map_png`)."""
    from aquascope.studio.document.model import Bullets, Callout, Document, Figure, Heading, KeyValue, Para, Table

    y = b["year"]
    cov = b["coverage"]
    n = int(cov["classed"])
    doc = Document(title=b.get("title") or "The observed year", subtitle=f"The state of the rivers in {y}",
                   kind="Annual bulletin", meta={"date": str(b.get("made", ""))[:10]}, status="")
    doc.add(KeyValue([("Year", y), ("Gauges classed", f"{n:,} of {int(cov['considered']):,} looked at"),
                      ("Made", str(b.get("made", ""))[:16].replace("T", " ") + " UTC"),
                      ("Method", "annual mean against the gauge's other years, HydroSOS classes")]))
    order = ["much_below", "below", "normal", "above", "much_above"]
    labels = {c["id"]: c["label"] for c in b["classes"]}
    if n:
        doc.add(Callout("In brief", _headline(b).split(": ", 1)[-1],
                        rows=[(labels[k][:1].upper() + labels[k][1:], f"{b['counts'][k]:,} gauges "
                               f"({b['shares'][k]} %)") for k in order]))
    doc.add(Para(b["summary"], style="lead"))
    if cov.get("line"):
        doc.add(Para(cov["line"]))
    if figure:
        far = (f" {mb._plural(outside, 'gauge')} far from the others {'is' if outside == 1 else 'are'} not drawn."
               if outside else "")
        doc.add(Figure("status_map", figure, f"The {n - outside:,} classed gauges coloured by where {y}'s mean flow "
                       f"sits against their other years. Country outlines: Natural Earth.{far}", path="map.png"))
    wmo = b.get("wmo") or {}
    if n and wmo.get("rows"):
        same = str(wmo.get("year")) == str(y)
        doc.add(Heading("Next to WMO's statement"))
        doc.add(Table("wmo", ["Class", f"Observed here, {y} (% of gauges)",
                              f"WMO, {wmo['year']} (% of basin area)"],
                      [[r["label"], f"{r['observed']} %", f"{r['wmo']} %"] for r in wmo["rows"]]
                      + [["Not represented", "", f"{wmo['no_data']} %"]],
                      ("The same three groups of classes, two different methods. " if same else
                       f"WMO has not published {y} yet; its latest statement is for {wmo['year']}. ")
                      + "Here: observed flow at the classed gauges, each against its own record. WMO: "
                      + str(wmo["basis"]) + ".",
                      align=["l", "r", "r"], notes=[str(wmo["citation"])]))
    cols = ["Much below", "Below", "Normal", "Above", "Much above"]
    if b["countries"]:
        doc.add(Heading("By country"))
        doc.add(Table("countries", ["Country", "Gauges", *cols, "Median percentile"],
                      [[c["name"], c["n"], *[c["counts"][k] for k in order],
                        f"{c['median_percentile']:.0f} ({c['median_label']})"] for c in b["countries"]],
                      "Classed gauges per country, by class, and the percentile of the median gauge.",
                      align=["l"] + ["r"] * 6 + ["l"],
                      notes=["A country is the catalogue's; the United Kingdom is England only (Environment "
                             "Agency)."] if any(c["country"] == "GBR" for c in b["countries"]) else []))
    if b["basins"]:
        doc.add(Heading("By river basin"))
        top = b["basins"][:15]
        doc.add(Table("basins", ["Basin (its largest gauge)", "Country", "Gauges", *cols, "Median percentile"],
                      [[bs["label"], ", ".join(bs.get("countries") or []), bs["n"], *[bs["counts"][k] for k in order],
                        f"{bs['median_percentile']:.0f}"] for bs in top],
                      f"The {len(top)} basins with the most classed gauges (BasinATLAS river basins with at least "
                      f"{mb.MIN_BASIN_GAUGES}).", align=["l", "l"] + ["r"] * 7))
    nt = b["notable"]
    doc.add(Heading("Notable gauges"))
    items = []
    for kind, word in (("record_low", "lowest"), ("record_high", "highest")):
        rs = nt[kind]
        total = nt[f"n_{kind}"]
        for r in rs[:mb.NOTABLE_N]:
            items.append(f"**{word.capitalize()} year on record** at {mb._gauge_name(r)} "
                         f"({mb.country_name(r.get('country'))}): {mb._fmt_q(r['value'])} m³/s, past "
                         f"{mb._fmt_q(r.get('previous'))} m³/s in {r.get('previous_year')} "
                         f"({r['n_years'] + 1} years of record).")
        if total > mb.NOTABLE_N:
            items.append(f"And {total - mb.NOTABLE_N:,} more gauges with their {word} year.")
    if items:
        doc.add(Bullets(items))
    else:
        doc.add(Para("No gauge set a new annual high or low."))
    far = nt["furthest_above"] + nt["furthest_below"]
    if far:
        doc.add(Table("furthest", ["Gauge", "Country", f"{y} mean (m³/s)", "Usual (m³/s)", "Of usual", "Class"],
                      [[mb._gauge_name(r), mb.country_name(r.get("country")), mb._fmt_q(r["value"]),
                        mb._fmt_q(r["median"]), mb._share(r["ratio"]),
                        r["label"] + (f", record {r['record']}" if r.get("record") else "")] for r in far],
                      "Furthest above and below normal: the year's mean as a share of the usual (median) year, "
                      f"among gauges classed above or below normal whose usual flow is at least "
                      f"{mb.MIN_USUAL_CMS:g} m³/s.", align=["l", "l", "r", "r", "r", "l"]))
    spells = nt.get("longest_low_flow") or []
    if spells:
        doc.add(Table("spells", ["Gauge", "Country", "Days", "From", "To", "Below (m³/s)"],
                      [[mb._gauge_name(r), mb.country_name(r.get("country")), f"{int(r['spell_days']):,}",
                        r["spell_start"], r["spell_end"], mb._fmt_q(r["low_flow_threshold"])] for r in spells],
                      "The longest low-flow spells: consecutive days below the gauge's own 10th percentile of daily "
                      f"flow, among gauges whose usual flow is at least {mb.MIN_USUAL_CMS:g} m³/s.",
                      align=["l", "l", "r", "l", "l", "r"]))
    doc.add(Heading("Coverage"))
    ex = cov["excluded"]
    left = cov.get("left_out_sources") or {}
    lines = [f"{int(cov['considered']):,} gauges with a mirrored discharge record were looked at and {n:,} classed."]
    for k, text in REASONS.items():
        if ex.get(k):
            lines.append(f"{mb._plural(int(ex[k]), 'gauge')} left out: {text}.")
    lines.append("Built from the Archive's mirror only: a gauge whose last weeks are not mirrored yet still counts "
                 f"when it has {MIN_YEAR_DAYS} days.")
    for s, k in sorted(left.items()):
        lines.append(f"{mb._plural(int(k), 'gauge')} of {mb._source_label(s)} left out for the licence (see Data "
                     "and licences).")
    doc.add(Bullets(lines))
    rows = [[mb._source_label(s), f"{int(v['considered']):,}", f"{int(v['classed']):,}"]
            for s, v in sorted(cov["by_source"].items())]
    if rows:
        doc.add(Table("sources", ["Source", "Looked at", "Classed"], rows, "Gauges per source.",
                      align=["l", "r", "r"], compact=True))
    doc.add(Heading("Method"))
    doc.add(Para(b["method"]["text"]))
    doc.add(Para(b["method"]["citation"], style="small"))
    doc.add(Heading("Data and licences"))
    doc.add(Bullets([f"{c['label']}: {c['attribution']} ({c['licence']})"
                     + (f"; {c['left_out']}" if c.get("left_out") else "") for c in b.get("credits") or []]
                    + ["Country outlines: Natural Earth (public domain)."]))
    doc.add(Para("Made by AquaScope from the Archive (huggingface.co/datasets/Rekin226/aquascope-gauges). "
                 "Observed data as the agencies publish them, some of it provisional.", style="small"))
    return doc.finalize()


def render_annual(b: dict[str, Any], fmt: str = "html", *, figure: bytes | None = None, outside: int = 0) -> str:
    """The annual bulletin as print-ready HTML (the Studio's report styles) or Markdown."""
    from aquascope.studio.document.render_html import render_html
    from aquascope.studio.document.render_md import render_markdown
    from aquascope.studio.document.style import HouseStyle

    doc = annual_document(b, figure=figure, outside=outside)
    if fmt in ("md", "markdown"):
        return render_markdown(doc)
    return render_html(doc, HouseStyle(organisation="AquaScope", status=""))


def write_annual(b: dict[str, Any], out: str | Path, *, figure: bool = True) -> dict[str, Any]:
    """Write ``<out>/bulletins/<YYYY>/``: ``bulletin.html``, ``bulletin.md``, ``bulletin.json``, ``map.png`` and
    ``status.parquet`` (one row per classed gauge, with its peak and spell). Returns the paths written."""
    import json

    folder = Path(out) / mb.FOLDER / b["year"]
    folder.mkdir(parents=True, exist_ok=True)
    drawn = mb.map_png(b) if figure else None
    png, outside = drawn if drawn else (None, 0)
    written: dict[str, Any] = {}
    if png:
        (folder / "map.png").write_bytes(png)
        written["map"] = str(folder / "map.png")
    (folder / "bulletin.html").write_text(render_annual(b, "html", figure=png, outside=outside), encoding="utf-8")
    (folder / "bulletin.md").write_text(render_annual(b, "md", figure=png, outside=outside), encoding="utf-8")
    (folder / "bulletin.json").write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), default=str),
                                         encoding="utf-8")
    written.update(html=str(folder / "bulletin.html"), markdown=str(folder / "bulletin.md"),
                   json=str(folder / "bulletin.json"))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [{**{k: r.get(k) for k in STATUS_COLUMNS}, "year": b["year"]} for r in b["gauges"]]
        schema = pa.schema([("source", pa.string()), ("station_id", pa.string()), ("year", pa.string()),
                            ("value", pa.float64()), ("n_days", pa.int32()), ("percentile", pa.float64()),
                            ("class", pa.string()), ("n_years", pa.int32()), ("median", pa.float64()),
                            ("ratio", pa.float64()), ("record", pa.string()), ("country", pa.string()),
                            ("basin_id", pa.int64()), ("peak_date", pa.string()), ("peak_value", pa.float64()),
                            ("low_flow_threshold", pa.float64()), ("spell_days", pa.int32()),
                            ("spell_start", pa.string()), ("spell_end", pa.string())])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), folder / "status.parquet", compression="zstd")
        written["status"] = str(folder / "status.parquet")
    except ImportError:
        logger.info("bulletin: status.parquet needs pyarrow (pip install 'aquascope[archive]')")
    return written


def update_index_year(previous: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    """``bulletins/index.json`` with this year added (or replaced) under ``years``, newest first. The months and
    ``latest`` (what the Explorer opens) are kept as they were."""
    prev = dict(previous or {})
    years = [e for e in prev.get("years") or [] if isinstance(e, dict) and e.get("year") != b["year"]]
    years.append({"year": b["year"], "label": b["label"], "made": b.get("made"),
                  "classed": b["coverage"]["classed"], "considered": b["coverage"]["considered"],
                  "counts": b["counts"], "headline": b.get("headline"), "sources": sorted(b["coverage"]["by_source"])})
    years.sort(key=lambda e: e["year"], reverse=True)
    prev["years"] = years
    prev["latest_year"] = years[0]["year"]
    prev.setdefault("months", [])
    prev.setdefault("folder", mb.FOLDER)
    prev["about"] = mb.INDEX_ABOUT
    return prev
