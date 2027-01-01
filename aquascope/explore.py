"""``(source, station) -> answer``: the entry point behind the Explorer and the MCP server.

:func:`analyze_station` fetches one station's observed record through
aquascope's own collectors and computes the Phase-0 analytics: hydrograph and
annual maxima, flood frequency (GEV by L-moments, Log-Pearson III with
confidence limits, an on-demand bootstrap GEV band), the flow-duration curve,
and a Mann-Kendall trend, plus the method citations. It runs unchanged in
CPython (tests, CLI, MCP) and inside Pyodide in the browser (the Explorer's
worker imports it from the wheel), so what any surface shows is exactly what
``pip install aquascope`` computes.

Everything returned is plain JSON: lists, dicts, numbers, strings, ``None``.
"""

from __future__ import annotations

import logging
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from aquascope.explorer_capabilities import EXPLORER_SOURCES  # noqa: F401 - public capability export
from aquascope.registry import SOURCES, build_collector
from aquascope.utils.http_client import IS_EMSCRIPTEN

logger = logging.getLogger(__name__)

RETURN_PERIODS = [2, 5, 10, 25, 50, 100]
MIN_YEARS_FOR_FFA = 10

#: How far back a full-record request reaches when the catalog has no start
#: date for the station (#270). Generous on purpose: the agencies filter
#: server-side, so asking for years that do not exist costs nothing, while a
#: 40-year cap silently cut the Thames at Kingston (catalogued from 1883) to
#: 39 annual maxima.
FULL_RECORD_YEARS = 150

#: CWA CODIS answers one calendar year per request and each takes several
#: seconds at the source, so that fetch is capped rather than asked in full.
CWA_MAX_YEARS = 10


class BrowserUnreachableError(RuntimeError):
    """The agency cannot be called from a browser page and the archive holds no mirror for the station.

    Raised only under Emscripten, in the Explorer's worker. Both Greek APIs
    answer ``Access-Control-Allow-Origin: http://localhost:3000`` and
    Hydroscope is plain http, so an XHR from the Explorer's origin is refused
    before any data moves. The collectors then see a failed request as an
    empty one and the station card said "no observations" (#408). This is
    the honest message instead, and the agency is never called.
    """


def _browser_unreachable_message(source: str, station_id: str) -> str:
    from aquascope.archive.observations import harvestable_variables

    meta = SOURCES[source]
    if harvestable_variables(source):
        archive = (
            "The AquaScope archive has no mirrored file for this station yet; "
            "the weekly harvest fills the mirror in over time."
        )
    elif meta.redistributable:
        archive = f"The AquaScope archive does not mirror {meta.label} observations yet."
    else:
        archive = (
            f"Its observations are not mirrored in the AquaScope archive because {meta.label} "
            f"publishes no terms that allow redistribution (licence: {meta.license})."
        )
    return (
        f"{meta.agency} cannot be reached from a browser: its API does not accept cross-origin "
        f"requests from web pages. {archive} The Python package reads it directly: "
        f"pip install aquascope, then aquascope.explore.fetch_series({source!r}, {station_id!r})."
    )

METHODS: dict[str, dict[str, str]] = {
    "gev_lmoments": {
        "name": "GEV fitted by L-moments",
        "text": "Annual maxima (calendar years) fitted to a Generalized Extreme Value distribution with "
        "L-moment estimators (Hosking 1990); return levels from the fitted quantile function.",
        "citation": "Hosking, J. R. M. (1990). L-moments: analysis and estimation of distributions using linear "
        "combinations of order statistics. J. R. Stat. Soc. B, 52(1), 105-124.",
    },
    "lp3": {
        "name": "Log-Pearson III (Bulletin 17C style)",
        "text": "Log-transformed annual maxima fitted to a Pearson type III distribution; station skew, "
        "frequency factors and analytical confidence limits after Bulletin 17C.",
        "citation": "England, J. F. Jr. et al. (2018). Guidelines for determining flood flow frequency, "
        "Bulletin 17C. USGS Techniques and Methods 4-B5.",
    },
    "gev_bootstrap": {
        "name": "GEV (MLE, L-moment seeded) with bootstrap CI",
        "text": "Maximum-likelihood GEV seeded from L-moments with the shape bounded to |k| <= 0.5; "
        "90 % confidence bands from 1,000 bootstrap resamples of the annual maxima.",
        "citation": "Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values. Springer.",
    },
    "fdc": {
        "name": "Flow-duration curve",
        "text": "Empirical exceedance probabilities of daily flow (Weibull plotting positions); "
        "Q95 and Q10 read from the curve.",
        "citation": "Vogel, R. M., & Fennessey, N. M. (1994). Flow-duration curves I: new interpretation and "
        "confidence intervals. J. Water Resour. Plann. Manage., 120(4), 485-504.",
    },
    "era5": {
        "name": "ERA5 reanalysis via Open-Meteo",
        "text": "Daily precipitation, 2 m temperature and FAO-56 reference evapotranspiration for the grid cell "
        "(about 9 km) containing the point, from ECMWF's ERA5 reanalysis served by Open-Meteo.",
        "citation": "Hersbach, H. et al. (2020). The ERA5 global reanalysis. Q. J. R. Meteorol. Soc., 146, "
        "1999-2049; Open-Meteo.com (CC BY 4.0).",
    },
    "geoglows": {
        "name": "GEOGLOWS v2 simulated discharge for a river reach",
        "text": "Daily discharge simulated for the river reach by the GEOGLOWS v2 hydrologic model: ERA5 runoff "
        "routed down the TDX-Hydro river network with Muskingum parameters, from 1940 to the latest update. "
        "Modelled, not observed: a gauge on the same river outranks it.",
        "citation": "Hales, R. C. et al. (2022). Advancing global hydrologic modeling with the GEOGloWS ECMWF "
        "streamflow service. J. Flood Risk Manag., doi:10.1111/jfr3.12859. GEOGLOWS v2 data, CC BY 4.0.",
    },
    "glofas": {
        "name": "GloFAS modelled discharge via Open-Meteo",
        "text": "Daily river discharge simulated by the Global Flood Awareness System (LISFLOOD, ~5 km grid) "
        "for the cell containing the point. Modelled, not observed: use it for context, not for design values.",
        "citation": "Harrigan, S. et al. (2020). GloFAS-ERA5 operational global river discharge reanalysis "
        "1979-present. Earth Syst. Sci. Data, 12, 2043-2060.",
    },
    "fao56": {
        "name": "FAO-56 reference evapotranspiration and aridity index",
        "text": "ET0 after Allen et al. (1998); aridity index = mean annual precipitation / mean annual ET0 "
        "(UNEP classes: hyper-arid < 0.05, arid < 0.2, semi-arid < 0.5, dry sub-humid < 0.65, humid otherwise).",
        "citation": "Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). Crop evapotranspiration. "
        "FAO Irrigation and Drainage Paper 56.",
    },
    "spi": {
        "name": "Standardized Precipitation Index",
        "text": "Monthly precipitation accumulated over 1, 3 and 12 months, a gamma distribution fitted per calendar "
        "month (a point mass at zero), the probability mapped to a standard-normal score; at or below -1 is drought.",
        "citation": "McKee, T. B., Doesken, N. J., & Kleist, J. (1993). The relationship of drought frequency and "
        "duration to time scales. Proc. 8th Conf. on Applied Climatology, 179-184; WMO (2012). Standardized "
        "Precipitation Index User Guide, WMO-No. 1090.",
    },
    "spei": {
        "name": "Standardized Precipitation-Evapotranspiration Index",
        "text": "The climatic water balance (precipitation minus PET) accumulated over the timescale, a log-logistic "
        "(generalized logistic) distribution fitted per calendar month by L-moments, the probability mapped to a "
        "standard-normal score; sees the evaporative-demand drought under warming that SPI misses.",
        "citation": "Vicente-Serrano, S. M., Begueria, S., & Lopez-Moreno, J. I. (2010). A multiscalar drought index "
        "sensitive to global warming: the Standardized Precipitation Evapotranspiration Index. J. Climate 23, "
        "1696-1718. doi:10.1175/2009JCLI2909.1",
    },
    "thornthwaite": {
        "name": "Thornthwaite potential evapotranspiration",
        "text": "Monthly PET from mean air temperature and the annual heat index, corrected for day length and the "
        "days in the month; a temperature-only approximation, the PET SPEI was introduced with.",
        "citation": "Thornthwaite, C. W. (1948). An approach toward a rational classification of climate. "
        "Geographical Review 38, 55-94.",
    },
    "sgi_propagation": {
        "name": "SPI to SGI drought propagation",
        "text": "Cross-correlation between SPI at several accumulation periods, lagged 0 to 24 months, and the "
        "Standardised Groundwater Index; the accumulation period and lag that maximise it say how long a rainfall "
        "deficit takes to reach the water table.",
        "citation": "Bloomfield, J. P., & Marchant, B. P. (2013). Analysis of groundwater drought building on the "
        "standardised precipitation index approach. Hydrol. Earth Syst. Sci. 17, 4769-4787.",
    },
    "supply_reliability": {
        "name": "Run-of-river supply reliability (flow-duration screening)",
        "text": "The fraction of days (and of years without a shortfall) on which the flow, less an environmental "
        "reserve kept in the river (Q95 by default) and capped at an abstraction share of the flow, meets the "
        "demand; a screening rule in the flow-duration-curve tradition of environmental-flow practice, not a "
        "storage-yield analysis.",
        "citation": "Vogel, R. M., & Fennessey, N. M. (1994). Flow-duration curves I. J. Water Resour. Plann. "
        "Manage. 120, 485-504; Smakhtin, V., & Eriyagama, N. (2008). Developing a software package for global "
        "desktop assessment of environmental flows. Environ. Model. Softw. 23, 1396-1406; Acreman, M., & Dunbar, "
        "M. J. (2004). Defining environmental river flow requirements: a review. Hydrol. Earth Syst. Sci. 8, 861-876.",
    },
    "crop_water": {
        "name": "FAO-56 crop water requirement from reanalysis ET0",
        "text": "Reference ET0 (FAO-56 Penman-Monteith from ERA5 via Open-Meteo) times the single crop coefficient "
        "over the FAO-56 stage lengths, effective rainfall subtracted, the net depth divided by the irrigation "
        "efficiency; the season repeated over the years of the window and averaged, the range kept.",
        "citation": "Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). Crop evapotranspiration. FAO "
        "Irrigation and Drainage Paper 56; FAO (2025). Crop evapotranspiration, revised edition, "
        "doi:10.4060/cd6621en; reanalysis-forced ET0 bias: Agric. Water Manage. (2024), "
        "doi:10.1016/j.agwat.2024.108732.",
    },
    "trend": {
        "name": "Mann-Kendall trend on annual means",
        "text": "Non-parametric Mann-Kendall test with Sen's slope on the annual mean series.",
        "citation": "Mann, H. B. (1945). Nonparametric tests against trend. Econometrica, 13, 245-259; "
        "Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. "
        "J. Am. Stat. Assoc., 63(324), 1379-1389.",
    },
    "who_screen": {
        "name": "WHO drinking-water guideline screen",
        "text": "Share of samples outside the WHO guideline range per recognised parameter; over 10 % is an alert, "
        "any exceedance a warning.",
        "citation": "World Health Organization (2022). Guidelines for drinking-water quality, 4th edition, "
        "incorporating the first and second addenda.",
    },
    "ccme_wqi": {
        "name": "CCME Water Quality Index 1.0",
        "text": "Scope (F1), frequency (F2) and amplitude (F3) of guideline exceedances over the sampled parameters, "
        "combined as 100 - sqrt(F1^2 + F2^2 + F3^2) / 1.732; Excellent 95-100, Good 80-94, Fair 65-79, "
        "Marginal 45-64, Poor 0-44. Guidelines: WHO 2022 (drinking), FAO 29 (irrigation) or CCME (aquatic life).",
        "citation": "CCME (2001). CCME Water Quality Index 1.0, User's Manual. Canadian Council of Ministers of the "
        "Environment, Winnipeg.",
    },
    "nsf_wqi": {
        "name": "NSF Water Quality Index",
        "text": "Nine parameters rated on their sub-index curves (digitised approximations of the published ones) and "
        "combined with the published weights; weights renormalised when parameters are missing.",
        "citation": "Brown, R. M., McClelland, N. I., Deininger, R. A. and Tozer, R. G. (1970). A water quality "
        "index: do we dare? Water and Sewage Works 117, 339-343.",
    },
    "iwqi": {
        "name": "Irrigation water quality (FAO 29)",
        "text": "SAR, sodium percentage and residual sodium carbonate (meq/L) with the USSL, Wilcox and Eaton classes, "
        "and the FAO 29 degree of restriction on use (none, slight to moderate, severe) per component.",
        "citation": "Ayers, R. S. and Westcot, D. W. (1985). Water quality for agriculture. FAO Irrigation and "
        "Drainage Paper 29, Rev. 1. FAO, Rome.",
    },
}


def _iso(d: Any) -> str | None:
    if d is None:
        return None
    if isinstance(d, (datetime, pd.Timestamp)):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    return str(d)


def _clean(x: Any) -> Any:
    """Make numbers JSON-safe (NaN/inf -> None)."""
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else round(x, 4)
    return x


# ── fetching ────────────────────────────────────────────────────────────────


def _records_to_series(records: list, prefer: str | None = None) -> tuple[pd.Series | None, str, str]:
    """Turn a list of aquascope readings into (series, variable, unit).

    Handles StreamflowReading, WaterLevelReading, ClimateReading and
    WaterQualitySample (discharge / gage height / rainfall parameters).
    """
    if not records:
        return None, "", ""
    rows: list[tuple[datetime, float]] = []
    variable, unit = "", ""
    for r in records:
        name = type(r).__name__
        if name == "StreamflowReading":
            variable, unit = "discharge", getattr(r, "unit", "m3/s")
            rows.append((r.reading_datetime, float(r.discharge_cms)))
        elif name == "WaterLevelReading":
            variable, unit = "water_level", getattr(r, "unit", "m")
            rows.append((r.reading_datetime, float(r.water_level)))
        elif name == "ClimateReading":
            if r.parameter != "rainfall_mm":
                continue
            variable, unit = "precipitation", getattr(r, "unit", "mm")
            rows.append((r.sample_datetime, float(r.value)))
        elif name == "WaterQualitySample":
            p = (r.parameter or "").lower()
            if "discharge" in p or p == "q":
                var = "discharge"
            elif "gage" in p or "level" in p or p == "h":
                var = "water_level"
            elif "rain" in p or "precip" in p:
                var = "precipitation"
            else:
                continue
            if prefer and var != prefer:
                continue
            variable, unit = var, getattr(r, "unit", "")
            rows.append((r.sample_datetime, float(r.value)))
    if not rows:
        return None, "", ""
    s = pd.Series({t: v for t, v in rows}).sort_index()
    s.index = pd.to_datetime(s.index, utc=True).tz_localize(None)
    s = s[~s.index.duplicated(keep="last")]
    # SI in, SI out: USGS gage height arrives in feet.
    if variable == "water_level" and str(unit).lower() in ("ft", "feet", "foot"):
        s = s * 0.3048
        unit = "m"
    return s, variable, unit


# Which agency parameter serves which archive variable.
_USGS_CODES = {"discharge": "00060", "water_level": "00065"}
# The fields the collector's normalise reads from a daily feature; the rest of the record stays on the server.
_USGS_SERIES_PROPERTIES = ("monitoring_location_id", "parameter_code", "time", "value", "approval_status", "qualifier")
_BOM_PARAMETERS = {
    "discharge": "Water Course Discharge",
    "water_level": "Water Course Level",
    "groundwater_level": "Ground Water Level",
}


def _parse_date(value: Any) -> date | None:
    """An ISO date (a date, a datetime or their string) as a date; ``None`` when it is not one."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def request_window(
    source: str, station_id: str, *, years: int | None = None, period_start: Any = None,
) -> dict[str, Any]:
    """The window a fetch asks for, and the words that say so (#270).

    ``years`` is an explicit cap: the last N years. Without it the whole record
    is requested, from the catalog's first date for the station when that is
    known (``period_start``, passed by a caller that holds the catalog row, else
    looked up in the catalog at hand, never downloaded), and otherwise from
    :data:`FULL_RECORD_YEARS` back. Returns ``start`` and ``end`` (dates),
    ``years`` (the cap, or ``None``), ``catalog_start`` (ISO string or ``None``)
    and ``asked``: the clause the fetch note carries, so the reader sees what
    was actually requested rather than what happened to come back.
    """
    end = datetime.now(timezone.utc).date()
    listed = _parse_date(period_start)
    if listed is None:
        from aquascope.archive.catalog import catalog_period

        listed = _parse_date(catalog_period(source, station_id)[0])
    if years is not None and years > 0:
        start = end - timedelta(days=int(years * 365.25))
        asked = f"last {int(years)} years requested (from {start.isoformat()})"
    elif listed is not None and listed < end:
        start = listed
        asked = f"full record requested (from {start.isoformat()}, the catalog's first date for this station)"
    else:
        start = end - timedelta(days=int(FULL_RECORD_YEARS * 365.25))
        asked = (
            f"full record requested (back to {start.isoformat()}; the catalog has no start date for this station)"
        )
    return {
        "start": start,
        "end": end,
        "years": int(years) if years else None,
        "catalog_start": listed.isoformat() if listed else None,
        "asked": asked,
    }


def _record_note(s: pd.Series | None, window: dict[str, Any]) -> str:
    """One sentence when the served record starts well after the catalog's first date.

    The Thames at Kingston is catalogued from 1883 and served from 1986: a
    reader who sees "full record requested" next to 39 annual maxima is told
    which of the two the agency actually answered with.
    """
    listed = _parse_date(window.get("catalog_start"))
    if s is None or s.empty or listed is None:
        return ""
    first = s.index.min().date()
    if (first - listed).days <= 366:
        return ""
    if window["start"] > listed:
        return (
            f" The catalog lists this station from {listed.isoformat()}; "
            f"only the last {window['years']} years were requested."
        )
    return f" The catalog lists this station from {listed.isoformat()}; the served record starts {first.isoformat()}."


def _fetched(s: pd.Series | None, var: str, unit: str, note: str, window: dict[str, Any]) -> dict[str, Any]:
    return {
        "series": s,
        "variable": var,
        "unit": unit,
        "note": note,
        "requested": {
            "start": window["start"].isoformat(),
            "end": window["end"].isoformat(),
            "years": window["years"],
            "catalog_start": window["catalog_start"],
        },
    }


#: Sources whose agency path serves only a recent window (PEGELONLINE's 31
#: days, waterlevel.ie's month file, CWA's capped years): an archive copy
#: shorter than the catalog span is still the longest record they can give.
_SHORT_WINDOW_SOURCES = frozenset({"pegelonline", "ireland_opw", "taiwan_cwa"})


def _agency_record_if_longer(
    source: str, station_id: str, var: str, archived: pd.Series, window: dict[str, Any],
) -> dict[str, Any] | None:
    """The agency's record when the archive copy is shorter than the catalog span and the agency serves more.

    Mirror files harvested before #270 hold the last 40 years only: USGS
    01013500 is catalogued from 1903 and its archive copy starts in 1986, so a
    study fitted 39 annual maxima where about 120 exist. When the catalog lists
    the station more than a year before the archive starts, the agency is asked
    for the full record; with a "last N years" cap, for that window, when it
    reaches more than a year before the archive copy does. Its answer is used only
    when it reaches further back than the archive; otherwise (or when the
    agency fails) the caller serves the archive and its note says what the
    catalog lists. ``None`` means: serve the archive.
    """
    if source in _SHORT_WINDOW_SOURCES:
        return None
    listed = _parse_date(window.get("catalog_start"))
    first = archived.index.min().date()
    # The earliest date asked for: the catalog's first date, or the start of a "last N years" window (never
    # before the catalog's first date). A window the archive copy already covers never calls the agency.
    target = listed
    if window.get("years"):
        target = window["start"] if listed is None or listed < window["start"] else listed
    if target is None or (first - target).days <= 366:
        return None
    if IS_EMSCRIPTEN and not SOURCES[source].browser_reachable:
        return None
    try:
        agency = fetch_series(source, station_id, prefer_archive=False, variable=var,
                              period_start=window["catalog_start"], years=window.get("years"))
    except Exception as exc:  # noqa: BLE001 - the archive copy is still a record
        logger.info("full-record fetch from the agency failed for %s/%s: %s", source, station_id, exc)
        return None
    s = agency.get("series")
    if s is None or s.empty or s.index.min().date() >= first:
        return None
    agency["note"] = (
        f"{agency['note']} The AquaScope archive holds only {first.isoformat()} to "
        f"{archived.index.max().date().isoformat()} for this station, so the "
        + ("requested window" if window.get("years") else "full record") + " came from the agency."
    )
    return agency


#: The sources :func:`fetch_series` can fetch a record from directly (its dispatch below); others need the
#: Archive's mirror or a record the user attaches.
DIRECT_FETCH_SOURCES = frozenset({"usgs", "uk_ea", "hubeau_hydrometrie", "pegelonline", "ireland_opw",
                                  "greece_hydroscope", "greece_openhi", "poland_imgw", "taiwan_cwa",
                                  "bom", "brazil_ana", "singapore_nea"})


def can_fetch(source: str) -> bool:
    """Whether AquaScope can fetch a station record from ``source`` (directly, or from the Archive's mirror)."""
    if source in DIRECT_FETCH_SOURCES:
        return True
    try:
        from aquascope.archive.observations import harvestable_variables

        return bool(harvestable_variables(source))
    except Exception:  # noqa: BLE001 - no archive module, no mirror
        return False


def fetch_series(
    source: str,
    station_id: str,
    *,
    years: int | None = None,
    prefer_archive: bool = True,
    variable: str | None = None,
    period_start: Any = None,
) -> dict[str, Any]:
    """Fetch the observed record for one station.

    The Archive is tried first (a harvested daily file, one HTTPS GET, no
    agency load) when ``prefer_archive`` is set and the source is one the
    harvest mirrors; otherwise, or when the archive has no file for the
    station, the record comes straight from the agency through aquascope's
    collector. ``variable`` asks for one variable (``discharge``,
    ``water_level``, ``precipitation``, ``groundwater_level``); by default the
    source's variables are tried in its preferred order (discharge first).

    By default the full record is requested (#270): from the catalog's first
    date for the station when it is known, else :data:`FULL_RECORD_YEARS` back.
    ``years`` caps that to the last N years, and ``period_start`` is the
    catalog's first date when the caller already holds the station's row (the
    Explorer does), saving the lookup. See :func:`request_window`.

    Returns ``{"series": pd.Series | None, "variable": str, "unit": str,
    "note": str, "requested": dict}``; ``note`` says where the data came from,
    what was requested and any record-length limit of the source, and
    ``requested`` is ``{"start", "end", "years", "catalog_start"}`` as ISO
    strings, so a page can show the request beside the record it got.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}")
    window = request_window(source, station_id, years=years, period_start=period_start)
    start, end, asked = window["start"], window["end"], window["asked"]
    note = ""

    if prefer_archive:
        from aquascope.archive.observations import ARCHIVE_UNITS, fetch_archived_series, harvestable_variables

        candidates = (variable,) if variable else harvestable_variables(source)
        for var in candidates:
            if var not in harvestable_variables(source):
                continue
            archived = fetch_archived_series(source, station_id, var)
            if archived is None or archived.empty:
                continue
            if window["years"]:
                archived = archived[archived.index >= pd.Timestamp(start)]
                if archived.empty:
                    continue  # nothing in the capped window: let the agency say the same
            note = (
                f"From the AquaScope archive (daily {var.replace('_', ' ')} harvested from "
                f"{SOURCES[source].agency}; {archived.index.min().date()} to {archived.index.max().date()}); "
                f"{asked}."
            )
            longer = _agency_record_if_longer(source, station_id, var, archived, window)
            if longer is not None:
                return longer
            return _fetched(archived, var, ARCHIVE_UNITS.get(var, ""), note + _record_note(archived, window),
                            window)

    if IS_EMSCRIPTEN and not SOURCES[source].browser_reachable:
        raise BrowserUnreachableError(_browser_unreachable_message(source, station_id))

    if source == "usgs":
        # Pass the catalog id as-is ("USGS-01646500" or another agency's "CA574-09527500");
        # the collector maps it onto the OGC monitoring_location_id.
        c = build_collector("usgs")
        # The series drops the drainage area, so skip its one-request-per-station lookup (a harvest of
        # 150 gauges spent 150 of its 1,000 hourly requests on it).
        c.lookup_catchment_area = False
        span = (end - start).days
        s, var, unit = None, "", ""
        for want in (variable,) if variable else ("discharge", "water_level"):
            code = _USGS_CODES.get(want or "")
            if code is None:
                continue
            # The daily mean (statistic 00003) only, as one slim page: USGS advises one page per query, and a
            # century of daily values is ~37,000 rows, under the API's 50,000-row page.
            recs = c.collect(station_id=station_id, days=span, collection="daily", parameter=code, statCd="00003",
                             limit=50_000, skip_geometry=True, properties=_USGS_SERIES_PROPERTIES, max_items=None)
            s, var, unit = _records_to_series(recs)
            if s is not None:
                break
        note = f"USGS daily values (Water Data API, daily mean); {asked}."
    elif source == "uk_ea":
        c = build_collector("uk_ea")
        measure, measure_var = _uk_ea_pick_measure(c, station_id, variable=variable)
        s = None
        var = unit = ""
        if measure:
            recs = c.collect(measure=measure, min_date=start.isoformat(), max_date=end.isoformat(), max_items=None)
            s, var, unit = _records_to_series(recs)
            if s is not None and measure_var == "groundwater_level":
                var = "groundwater_level"  # WaterLevelReading, but the measure is a borehole / tubewell
        note = f"Environment Agency Hydrology API, measure {measure or 'n/a'}; {asked}."
    elif source == "hubeau_hydrometrie":
        c = build_collector("hubeau_hydrometrie")
        s, var, unit = None, "", ""
        if variable in (None, "discharge"):
            # Long record first: obs_elab QmnJ is the daily mean discharge (multi-decade where the
            # station computes it); fall back to the real-time feed (last 30 days) for H-only stations.
            recs = c.collect(
                code_station=station_id, elaborated="QmnJ", date_debut_obs=start.isoformat(),
                date_fin_obs=end.isoformat(), size=20_000, max_items=None,
            )
            s, var, unit = _records_to_series(recs)
            note = f"Hub'Eau elaborated daily mean discharge (obs_elab QmnJ); {asked}."
        if s is None and variable in (None, "discharge"):
            recs = c.collect(code_station=station_id, grandeur_hydro="Q", days=30)
            s, var, unit = _records_to_series(recs)
            note = "Hub'Eau real-time observations (last 30 days); this station has no elaborated daily discharge."
        if s is None and variable in (None, "water_level"):
            recs = c.collect(code_station=station_id, grandeur_hydro="H", days=30)
            s, var, unit = _records_to_series(recs)
            note = "Hub'Eau real-time water level (last 30 days)."
    elif source == "pegelonline":
        c = build_collector("pegelonline")
        recs = c.collect(station_id=station_id, timeseries=("Q", "W"), days=31)
        s, var, unit = _records_to_series(recs, prefer=variable or "discharge")
        if s is None and not variable:
            s, var, unit = _records_to_series(recs)
        note = "PEGELONLINE serves the last 31 days only."
    elif source == "ireland_opw":
        c = build_collector("ireland_opw")
        recs = c.collect(stations=[{"properties": {"ref": station_id}}])
        s, var, unit = _records_to_series(recs)
        note = "waterlevel.ie month file (15-minute levels, last month)."
    elif source in ("greece_hydroscope", "greece_openhi"):
        # Both Greek sources are Enhydris and both filter server-side, so the
        # requested window is pushed down rather than sliced here: one OpenHi
        # series is 12.9 MB whole. Variables are tried in the order the source
        # is actually deep in, which differs between the two (Hydroscope is a
        # rainfall and stage archive, OpenHi leads with live discharge).
        c = build_collector(source)
        s, var, unit = None, "", ""
        order = ("discharge", "water_level", "precipitation")
        for want in (variable,) if variable else order:
            if want not in SOURCES[source].variables:
                continue
            recs = c.collect(variable=want, station_ids=[station_id], start=start, end=end)
            s, var, unit = _records_to_series(recs)
            if s is not None:
                break
        if source == "greece_hydroscope":
            note = (
                "Hydroscope, the Greek national databank (an archive: daily stage ends 2013, "
                f"monthly discharge mostly in the 2000s, rainfall reaches 2019); {asked}."
            )
        else:
            note = f"OpenHi.net (ITIA/NTUA) telemetry, 15-minute where the station reports it; {asked}."
    elif source == "poland_imgw":
        # The archive is one zip per hydrological month (to 2022) or year, so
        # the window is pushed down to pick files; the collector caches every
        # zip on disk and every parsed file in memory for the rest of the run.
        c = build_collector("poland_imgw")
        s, var, unit = None, "", ""
        for want in (variable,) if variable else ("discharge", "water_level"):
            recs = c.collect(variable=want, station_ids=[station_id], start=start, end=end)
            s, var, unit = _records_to_series(recs)
            if s is not None:
                break
        note = (
            "IMGW-PIB daily archive, hydrological-year files (November to October, published once the "
            f"year has ended, so the record stops at the last October; today's reading is in the live API); {asked}."
        )
    elif source == "bom":
        # KiWIS serves the quality-checked daily mean for any window in one request; a gauge often carries
        # level only (A4261794 has no discharge series), so level is the fallback, not an error.
        c = build_collector("bom")
        s, var, unit = None, "", ""
        for want in (variable,) if variable else ("discharge", "water_level"):
            parameter_type = _BOM_PARAMETERS.get(want or "")
            if parameter_type is None:
                continue
            recs = c.collect(station_id=station_id, parameter_type=parameter_type,
                             start_date=start.isoformat(), end_date=end.isoformat())
            s, var, unit = _records_to_series(recs)
            if s is not None:
                # One value per local day, stamped 00:30 local time; index it by the day.
                s = s.groupby(s.index.normalize()).last()
                if want == "groundwater_level":
                    var = "groundwater_level"  # WaterLevelReading, but the series is a bore
                break
        note = (
            "BOM Water Data Online, quality-checked daily mean (DMQaQc.Merged.DailyMean.24HR; it trails real "
            f"time by weeks while the data are checked); {asked}."
        )
    elif source == "brazil_ana":
        # The conventional network (HidroSerieHistorica) is the long, no-credential daily record, and one
        # request returns the whole window. The telemetric network needs an ANA account and serves sub-daily
        # readings, so it is not used here. A per-row station-name lookup would page the whole SNIRH catalog.
        c = build_collector("brazil_ana")
        c.enrich_from_catalog = False
        s, var, unit = None, "", ""
        for want in (variable,) if variable else ("discharge", "water_level"):
            if want not in ("discharge", "water_level", "precipitation"):
                continue
            recs = c.collect(station_ids=[station_id], mode="historical", variables=(want,),
                             start_date=start.isoformat(), end_date=end.isoformat())
            s, var, unit = _records_to_series(recs)
            if s is not None:
                break
        note = (
            "ANA Hidroweb conventional network (HidroSerieHistorica): daily values, reviewed (Consistido) "
            "preferred over provisional (Bruto), published in batches months behind real time; stations on the "
            f"telemetric or water-quality networks only have no record here; {asked}."
        )
    elif source == "singapore_nea":
        # A day costs up to 12 requests for every gauge together. A map click
        # fetches just the latest report. Keep its exact time in the note, as
        # the Explorer's daily chart must not imply a daily rainfall total.
        today = datetime.now(timezone(timedelta(hours=8))).date()
        window.update(start=today, end=today, years=None)
        if variable not in (None, "precipitation"):
            return _fetched(None, "", "", "Singapore NEA gauges report rainfall only.", window)
        recs = build_collector(source).collect(station_id=station_id)
        note = "Singapore NEA, latest five-minute rainfall total only"
        s = None
        if recs:
            # Keep the offset: converting to UTC puts a midnight total on the previous chart day.
            last = recs[-1]
            s = pd.Series({last.sample_datetime: last.value})
            note += f" ({last.sample_datetime.isoformat()})"
        note += ". Use the collector with start_date for historical reports."
        return _fetched(s, "precipitation", "mm", note, window)
    elif source == "taiwan_cwa":
        # CODIS answers one calendar year per request and each takes several
        # seconds at the source, so the full record is never asked for here:
        # CWA_MAX_YEARS keeps the click-to-chart wait tolerable, and the note
        # says so rather than claiming the whole record was requested.
        cwa_years = min(int(years), CWA_MAX_YEARS) if years else CWA_MAX_YEARS
        cwa_start = end - timedelta(days=int(cwa_years * 365.25))
        window.update(start=cwa_start, years=cwa_years)
        c = build_collector("taiwan_cwa")
        recs = c.collect(station_ids=[station_id], start=cwa_start.isoformat(), end=end.isoformat())
        s, var, unit = _records_to_series(recs)
        note = (
            f"CWA CODIS daily rainfall, last {cwa_years} years requested, not the full record "
            f"(one request per year at the source, a few seconds each; capped at {CWA_MAX_YEARS} years)."
        )
    else:
        raise ValueError(f"{source} has no Explorer fetch path yet")

    if variable and s is not None and var != variable:
        s, var, unit = None, "", ""  # the station has no record of the variable asked for
    return _fetched(s, var, unit, note + _record_note(s, window), window)


# EA stations publish several measures per property (daily min / mean / max,
# 15-minute instantaneous, and for boreholes the manual "dipped" readings).
# One series at a time: per variable, the daily statistic that best stands
# for the day comes first; the 15-minute series is the last resort.
_UK_EA_VARIABLE_ORDER = ("discharge", "water_level", "precipitation", "groundwater_level")
_UK_EA_STAT_ORDER = (
    (86400, "mean"), (86400, "total"), (86400, "maximum"), (0, "instantaneous"), (900, "instantaneous"),
)


def _uk_ea_measure_variable(m: dict) -> str | None:
    """Archive variable served by an EA measure, from its parameter, unit and notation."""
    parameter = str(m.get("parameter") or "")
    unit = str(m.get("unitName") or m.get("unit") or "")
    mid = str(m.get("@id") or "")
    if parameter == "flow":
        return "discharge"
    if parameter == "rainfall":
        return "precipitation"
    if parameter == "groundwaterLevel" or "-gw-" in mid or unit.startswith("mAOD"):
        return "groundwater_level"
    if parameter == "level":
        return "water_level"
    return None


def _uk_ea_pick_measure(collector, station_id: str, *, variable: str | None = None) -> tuple[str | None, str | None]:
    """Return ``(measure notation, variable)`` to fetch for a station, or ``(None, None)``.

    ``variable`` restricts the choice to measures serving that archive variable;
    otherwise variables are tried in ``_UK_EA_VARIABLE_ORDER`` (flow first).
    """
    try:
        data = collector.client.get_json(f"id/stations/{station_id}.json")
    except Exception as exc:  # noqa: BLE001
        logger.info("uk_ea station lookup failed for %s: %s", station_id, exc)
        return None, None
    items = data.get("items") or []
    station = items[0] if isinstance(items, list) and items else items
    measures = station.get("measures") or []
    if isinstance(measures, dict):
        measures = [measures]

    def stat(m: dict) -> str:
        v = m.get("valueStatistic")
        v = v.get("@id", "") if isinstance(v, dict) else str(v or "")
        return v.rsplit("/", 1)[-1]

    def notation(m: dict) -> str | None:
        mid = m.get("@id")
        return str(mid).rsplit("/", 1)[-1] if mid else None  # the collector wants the notation, not the URL

    wanted = (variable,) if variable else _UK_EA_VARIABLE_ORDER
    for want in wanted:
        mine = [m for m in measures if _uk_ea_measure_variable(m) == want and m.get("@id")]
        for period, statistic in _UK_EA_STAT_ORDER:
            for m in mine:
                if int(m.get("period") or 0) == period and stat(m) == statistic:
                    return notation(m), want
        if mine:
            daily = [m for m in mine if int(m.get("period") or 0) == 86400]
            return notation((daily or mine)[0]), want
    if variable or not measures:
        return None, None
    return notation(measures[0]), _uk_ea_measure_variable(measures[0])


# ── analytics ───────────────────────────────────────────────────────────────


def _annual_max(s: pd.Series) -> pd.Series:
    daily = s.resample("D").mean()
    counts = daily.resample("YS").count()
    am = daily.resample("YS").max()
    # keep years with at least ~80 % coverage so a partial first/last year does not fake a low maximum
    return am[counts >= 292].dropna()


def _annual_max_days(s: pd.Series, years: list[int]) -> list[str]:
    """The day each year's maximum daily mean fell on (``YYYY-MM-DD``), for the years in ``years``.

    The hydrograph draws each annual maximum on its own day, so clicking a peak can move the map date
    there (#522); the first day wins a tie.
    """
    daily = s.resample("D").mean().dropna()
    if not len(daily):
        return []
    peak_days = daily.groupby(daily.index.year).idxmax()
    return [pd.Timestamp(peak_days[y]).strftime("%Y-%m-%d") if y in peak_days.index else None for y in years]


def analyze_series(s: pd.Series, variable: str, unit: str, *,
                   return_periods: list[float] | None = None,
                   exclude_years: list[int] | None = None) -> dict[str, Any]:
    """Compute Phase-0 analytics for a series. Pure function, JSON-safe output.

    ``return_periods`` picks the T the fits report (default 2, 5, 10, 25, 50 and 100 years); a study that
    asks for a 200-year flow passes the list with 200 in it. ``exclude_years`` drops those years' annual maxima
    from the flood fit, its trend and step-change tests (a year a hydrologist judges unreliable: a dam break, a
    rating that was later revised); the dropped maxima are kept under ``annual_max_excluded`` so a figure can
    show them.
    """
    rps = _return_periods(return_periods)
    from aquascope.hydrology.flood_frequency import fit_gev_lmoments, fit_lp3
    from aquascope.hydrology.flow_duration import flow_duration_curve

    s = s.dropna()
    out: dict[str, Any] = {
        "variable": variable,
        "unit": unit,
        "n": int(len(s)),
        "start": _iso(s.index.min()) if len(s) else None,
        "end": _iso(s.index.max()) if len(s) else None,
        "years": round((s.index.max() - s.index.min()).days / 365.25, 1) if len(s) > 1 else 0.0,
        "stats": {
            "mean": _clean(float(s.mean())) if len(s) else None,
            "median": _clean(float(s.median())) if len(s) else None,
            "min": _clean(float(s.min())) if len(s) else None,
            "max": _clean(float(s.max())) if len(s) else None,
        },
        "methods": [],
        "notes": [],
    }
    if not len(s):
        return out
    from aquascope.claims import content_digest

    # Hash every analyzed observation before the plotting series is decimated.
    out["data_snapshot"] = content_digest({
        "variable": variable, "unit": unit,
        "observations": [[t.isoformat(), float(v) if math.isfinite(float(v)) else None] for t, v in s.items()],
    })
    out["sampling"] = _sampling(int(len(s)), float(out["years"]))

    # hydrograph: daily means, capped at ~25k points for the browser
    daily = s.resample("D").mean().dropna()
    out["series_downsampled"] = len(daily) > 25_000
    if len(daily) > 25_000:
        daily = daily.iloc[:: int(math.ceil(len(daily) / 25_000))]
    out["series"] = {"t": [d.strftime("%Y-%m-%d") for d in daily.index], "v": [_clean(float(v)) for v in daily.values]}

    am = _annual_max(s)
    drop = sorted({int(y) for y in exclude_years or [] if str(y).strip().lstrip("-").isdigit()})
    if drop:
        dropped = am[am.index.year.isin(drop)]
        am = am[~am.index.year.isin(drop)]
        out["annual_max_excluded"] = {"year": [int(y) for y in dropped.index.year],
                                      "v": [_clean(float(v)) for v in dropped.values]}
        out["notes"].append(f"Excluded from the flood fit at the analyst's request: "
                            f"{', '.join(str(y) for y in drop)}.")
    am_years = [int(y) for y in am.index.year]
    out["annual_max"] = {"year": am_years, "v": [_clean(float(v)) for v in am.values],
                         "date": _annual_max_days(s, am_years)}
    out["eligibility"] = {
        "flood_frequency": variable == "discharge" and len(am) >= MIN_YEARS_FOR_FFA,
        "complete_years": len(am), "minimum_years": MIN_YEARS_FOR_FFA,
        "coverage_rule": "At least 292 observed days in each included year",
        "scope": "Exploratory daily-mean flood screening, not regulatory design certification",
    }

    if variable == "discharge":
        fdc = flow_duration_curve(daily)
        step = max(1, len(fdc.exceedance) // 200)
        out["fdc"] = {
            "exceedance": [_clean(float(x)) for x in fdc.exceedance[::step]],
            "q": [_clean(float(x)) for x in fdc.discharge[::step]],
            "q95": _clean(float(fdc.percentiles.get(95, float("nan")))),
            "q50": _clean(float(fdc.percentiles.get(50, float("nan")))),
            "q10": _clean(float(fdc.percentiles.get(10, float("nan")))),
        }
        out["methods"].append(METHODS["fdc"])

        if len(am) >= MIN_YEARS_FOR_FFA:
            ffa: dict[str, Any] = {"n_years": int(len(am)), "return_periods": rps, "fits": {}}
            # The record maximum and its Weibull plotting position, T = (n + 1) / 1: the fits are also evaluated
            # there, so a gate can say whether the largest observed event sits inside the fit (#416).
            n_am = int(len(am))
            t_max = float(n_am + 1)
            i_max = int(am.values.argmax())
            ffa["record_max"] = {"value": _clean(float(am.values[i_max])), "year": int(am.index[i_max].year),
                                 "empirical_return_period": t_max, "n_years": n_am,
                                 "plotting_position": "Weibull, T = (n + 1) / rank"}
            rps_plus = [*rps, t_max] if t_max not in rps else list(rps)
            try:
                g = fit_gev_lmoments(am, return_periods=rps_plus)
                ffa["fits"]["gev_lmoments"] = {
                    "estimator": "gev_lmoments",
                    "q": [_clean(float(g.return_periods[rp])) for rp in rps],
                    "q_by_T": {f"{rp:g}": _clean(float(g.return_periods[rp])) for rp in rps},
                    "at_record_max": _clean(float(g.return_periods[t_max])),
                    "params": [_clean(float(p)) for p in g.params],
                }
                out["methods"].append(METHODS["gev_lmoments"])
            except Exception as exc:  # noqa: BLE001
                ffa["fits"]["gev_lmoments"] = {"error": str(exc)}
            try:
                lp3 = fit_lp3(am, return_periods=rps_plus, ci_level=0.90)
                ffa["fits"]["lp3"] = {
                    "estimator": "lp3_log_moments", "ci_level": 0.90,
                    "interval_method": "variance_of_estimate",
                    "q": [_clean(float(lp3.return_periods[rp])) for rp in rps],
                    "q_by_T": {f"{rp:g}": _clean(float(lp3.return_periods[rp])) for rp in rps},
                    "at_record_max": _clean(float(lp3.return_periods[t_max])),
                    "ci": [[_clean(float(a)), _clean(float(b))] for a, b in
                           (lp3.confidence_intervals.get(rp, (float("nan"), float("nan"))) for rp in rps)],
                    "params": [_clean(float(p)) for p in lp3.params],
                }
                out["methods"].append(METHODS["lp3"])
            except Exception as exc:  # noqa: BLE001
                ffa["fits"]["lp3"] = {"error": str(exc)}
            # A stationary fit assumes the maxima have no trend; the pre-test on annual means says nothing
            # about that, so the maxima get their own Mann-Kendall (#416).
            if n_am >= 8:
                try:
                    from aquascope.analysis.trends import mann_kendall, sens_slope

                    mk_am = mann_kendall(am.values)
                    # Sen's slope against the calendar year: a year missing from the record is a gap in time,
                    # not one step (#668).
                    sl_am = sens_slope(am.values, years=am.index.year)
                    ffa["amax_trend"] = {
                        "on": "annual maxima",
                        "p_value": _clean(float(mk_am.p_value)),
                        "tau": _clean(float(mk_am.tau)),
                        "trend": str(mk_am.trend),
                        "sens_slope_per_year": _clean(float(sl_am.slope)),
                        "n_years": int(mk_am.n_samples),
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.info("amax trend skipped: %s", exc)
            # A stationary fit also assumes no step change (a dam, a new rating, a shift in regime): Pettitt's
            # test on the same maxima (#376). A shift does not stop the fit; the Interpreter grades it indicative.
            if n_am >= 10:
                try:
                    from aquascope.advanced import _pettitt

                    x = am.to_numpy(dtype=float)
                    t, _k, p_shift = _pettitt(x)
                    years = [int(getattr(d, "year", d)) for d in am.index]
                    before, after = x[: t + 1], x[t + 1:]
                    ffa["amax_change"] = {
                        "on": "annual maxima", "test": "Pettitt", "n_years": int(len(x)),
                        "change_year": years[t + 1], "p_value": _clean(float(p_shift)),
                        "significant": bool(p_shift < 0.05),
                        "mean_before": _clean(float(before.mean())), "mean_after": _clean(float(after.mean())),
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.info("amax change test skipped: %s", exc)
            out["ffa"] = ffa
        else:
            out["notes"].append(
                f"Flood frequency needs at least {MIN_YEARS_FOR_FFA} complete years of daily flow; this record has "
                f"{len(am)}."
            )

    # Trend on annual means of the well-covered years. "Well covered" is relative
    # to the record's own sampling (daily gauges vs monthly borehole dips), so a
    # 40-year manual groundwater record still gets a trend.
    counts = s.resample("YS").count()
    typical = float(counts[counts > 0].median()) if (counts > 0).any() else 0.0
    covered = counts[counts >= 0.8 * typical].index if typical else counts.index[:0]
    if len(covered) >= 8:
        try:
            from aquascope.analysis.trends import mann_kendall, sens_slope

            annual_mean = s.resample("YS").mean().reindex(covered).dropna()
            mk = mann_kendall(annual_mean.values)
            # As for the annual maxima: the means carry their calendar year (#668).
            slope = sens_slope(annual_mean.values, years=annual_mean.index.year)
            out["trend"] = {
                "on": "annual mean",
                "p_value": _clean(float(mk.p_value)),
                "tau": _clean(float(mk.tau)),
                "trend": str(mk.trend),
                "sens_slope_per_year": _clean(float(slope.slope)),
                "n_years": int(mk.n_samples),
            }
            out["methods"].append(METHODS["trend"])
        except Exception as exc:  # noqa: BLE001
            logger.info("trend skipped: %s", exc)
    return out


#: Observations a year that a resolution label implies, and the floor a record must reach to be called that
#: (about 55 %, so gaps do not turn a daily record into a weekly one).
RESOLUTION_PER_YEAR: dict[str, float] = {"daily": 365.0, "weekly": 52.0, "monthly": 12.0, "quarterly": 4.0,
                                          "annual": 1.0}


def _sampling(n: int, years: float) -> dict[str, Any]:
    """How densely a record is sampled: observations, span, observations a year, and the resolution that rate
    implies. A payload carries it so a gate (``sampling_density``) can refuse "assumed daily" over five a year."""
    per_year = (n / years) if years and years > 0 else float(n)
    inferred = "sparse"
    for label in ("daily", "weekly", "monthly", "quarterly", "annual"):
        if per_year >= 0.55 * RESOLUTION_PER_YEAR[label]:
            inferred = label
            break
    return {"n": int(n), "span_years": _clean(float(years)), "per_year": _clean(round(float(per_year), 2)),
            "inferred_resolution": inferred}


def _return_periods(return_periods: Any) -> list[Any]:
    """The T list a fit reports: the default, or the caller's, always with the defaults it names, sorted."""
    if not return_periods:
        return list(RETURN_PERIODS)
    out: list[float] = []
    for x in list(return_periods):
        try:
            v = float(x)
        except (TypeError, ValueError):
            continue
        if v >= 1.01 and v not in out:
            out.append(v)
    out = sorted(out) or list(RETURN_PERIODS)
    return [int(v) if float(v).is_integer() else v for v in out]


def flood_ci(s: pd.Series, *, return_periods: list[float] | None = None,
             exclude_years: list[int] | None = None) -> dict[str, Any]:
    """The slow part: bootstrap GEV confidence bands (called on demand), on the same maxima as the fits."""
    from aquascope.hydrology.flood_frequency import fit_gev

    rps = _return_periods(return_periods)
    am = _annual_max(s.dropna())
    if exclude_years:
        am = am[~am.index.year.isin([int(y) for y in exclude_years])]
    r = fit_gev(am, return_periods=rps, ci_level=0.90)
    return {
        "estimator": "gev_mle_with_lmoments_fallback", "ci_level": 0.90,
        "interval_method": "nonparametric_bootstrap_percentile",
        "q": [_clean(float(r.return_periods[rp])) for rp in rps],
        "ci": [[_clean(float(a)), _clean(float(b))] for a, b in
               (r.confidence_intervals.get(rp, (float("nan"), float("nan"))) for rp in rps)],
        "params": [_clean(float(p)) for p in r.params],
        "n_bootstrap": r.n_bootstrap,
        "n_bootstrap_discarded": r.n_bootstrap_discarded,
        "method": METHODS["gev_bootstrap"],
    }


def analyze_station(
    source: str,
    station_id: str,
    *,
    years: int | None = None,
    store: dict[str, Any] | None = None,
    variable: str | None = None,
    period_start: Any = None,
    return_periods: list[float] | None = None,
    exclude_years: list[int] | None = None,
) -> dict[str, Any]:
    """Fetch + analyse one station. The entry point the browser worker calls.

    Pass ``store`` (any dict) to keep the fetched pandas Series under
    ``store["series"]`` for follow-up calls such as :func:`flood_ci` and
    :func:`to_csv` without a second fetch. ``variable`` picks one of the
    station's variables (default: the source's preferred one, discharge first).
    By default the full record is requested (#270); ``years`` caps it to the
    last N years, and ``period_start`` is the catalog's first date when the
    caller already holds the station's row. ``fetch_note`` in the result says
    what was requested and what came back; ``requested`` carries the window.
    """
    meta = SOURCES[source]
    try:
        fetched = fetch_series(source, station_id, years=years, variable=variable, period_start=period_start)
    except BrowserUnreachableError as exc:
        # Not an empty record: the page cannot ask. Say so, and never "no observations" (#408).
        return {
            "source": source, "station_id": station_id, "agency": meta.agency,
            "license": meta.license, "attribution": meta.attribution,
            "fetch_note": "", "requested": None, "n": 0, "error": str(exc), "browser_unreachable": True,
        }
    if store is not None:
        store["series"] = fetched["series"]
        store["source"], store["station_id"] = source, station_id
    result: dict[str, Any] = {
        "source": source,
        "station_id": station_id,
        "agency": meta.agency,
        "license": meta.license,
        "attribution": meta.attribution,
        "fetch_note": fetched["note"],
        "requested": fetched.get("requested"),
        "archive_revision": (fetched["series"].attrs.get("archive_revision")
                             if fetched["series"] is not None else None),
    }
    s = fetched["series"]
    if s is None or s.empty:
        result.update({"n": 0, "error": "The source returned no observations for this station."})
        return result
    result.update(analyze_series(s, fetched["variable"], fetched["unit"], return_periods=return_periods,
                                 exclude_years=exclude_years))
    return result


# ── water-quality samples ───────────────────────────────────────────────────
# The archive carries no water-quality variables until Phase 3 (#188), so the
# samples come straight from the agency: USGS daily water-quality values and
# the Water Quality Portal's discrete samples. A screening, not a bulk
# download: the window and the parameter list are capped by default.

#: The USGS daily-value parameter codes the catalog's ``water_quality`` flag stands for.
USGS_WQ_CODES: dict[str, str] = {"temperature": "00010", "conductivity": "00095", "dissolved_oxygen": "00300",
                                 "ph": "00400"}
_USGS_WQ_NAMES = {"temperature": "temperature", "temp": "temperature", "water temperature": "temperature",
                  "conductivity": "conductivity", "specific conductance": "conductivity", "ec": "conductivity",
                  "dissolved oxygen": "dissolved_oxygen", "dissolved_oxygen": "dissolved_oxygen",
                  "do": "dissolved_oxygen", "ph": "ph"}
#: WQP characteristic names asked for by default, per use: a screening list, not the portal's whole catalogue.
WQP_CHARACTERISTICS: dict[str, tuple[str, ...]] = {
    "drinking": ("pH", "Dissolved oxygen (DO)", "Temperature, water", "Specific conductance", "Turbidity",
                 "Nitrate", "Escherichia coli", "Arsenic", "Lead", "Fluoride"),
    "irrigation": ("Specific conductance", "Sodium", "Calcium", "Magnesium", "Potassium", "Bicarbonate",
                   "Chloride", "Boron", "pH", "Nitrate", "Total dissolved solids"),
    "aquatic life": ("pH", "Dissolved oxygen (DO)", "Temperature, water", "Nitrate", "Chloride", "Arsenic",
                     "Lead", "Copper", "Zinc", "Cadmium"),
}
WQ_DEFAULT_YEARS = 5
WQ_MAX_SAMPLES = 20_000


def water_quality_samples(
    source: str,
    station_id: str,
    *,
    years: int | None = None,
    parameters: list[str] | None = None,
    use: str | None = None,
    max_samples: int = WQ_MAX_SAMPLES,
) -> dict[str, Any]:
    """Sampled water-quality parameters at one station, as tidy rows with counts, units, period and licence.

    ``years`` caps the window (default :data:`WQ_DEFAULT_YEARS`, the last
    five years; ``0`` asks for the full record from the catalog's first date).
    ``parameters`` names what to fetch (USGS: temperature, conductivity,
    dissolved oxygen, pH, or their codes; WQP: characteristic names); without
    it the USGS four are fetched, or the WQP screening list for ``use``
    (``drinking`` by default, ``irrigation``, ``aquatic life``). The ``samples``
    rows (``datetime``, ``parameter``, ``value``, ``unit``) feed the workbench's
    ``wqi``, ``iwqi`` and ``who_screen`` directly, or a study step through
    ``from_step``.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}")
    meta = SOURCES[source]
    if "water_quality" not in meta.variables:
        raise ValueError(f"{source} carries no water-quality samples")
    cap = WQ_DEFAULT_YEARS if years is None else int(years)
    window = request_window(source, station_id, years=cap if cap > 0 else None)
    start, end, asked = window["start"], window["end"], window["asked"]
    use_key = str(use or "drinking").strip().lower().replace("_", " ")
    if use_key not in WQP_CHARACTERISTICS:
        use_key = "drinking"

    if source == "usgs":
        codes: list[str] = []
        for p in parameters or list(USGS_WQ_CODES):
            key = str(p).strip().lower()
            if key in USGS_WQ_CODES.values():
                codes.append(key)
            elif _USGS_WQ_NAMES.get(key) in USGS_WQ_CODES:
                codes.append(USGS_WQ_CODES[_USGS_WQ_NAMES[key]])
        if not codes:
            raise ValueError(f"USGS daily water-quality values cover {sorted(USGS_WQ_CODES)} only; got {parameters}")
        c = build_collector("usgs")
        recs = c.collect(station_id=station_id, days=(end - start).days, collection="daily",
                         parameter=",".join(sorted(set(codes))), statCd="00003", max_items=None)
        note = (f"USGS daily mean values (Water Data API, statistic 00003) for parameter codes "
                f"{', '.join(sorted(set(codes)))}; {asked}.")
    elif source == "wqp":
        names = list(parameters) if parameters else list(WQP_CHARACTERISTICS[use_key])
        c = build_collector("wqp")
        recs = c.collect(site_id=station_id, characteristic_name=names, start_date=start.strftime("%m-%d-%Y"),
                         end_date=end.strftime("%m-%d-%Y"), max_results=int(max_samples))
        note = (f"Water Quality Portal (WQX 3.0) discrete samples for {len(names)} characteristics; {asked}. "
                "The portal is slow on large windows, so the window and the characteristic list are capped.")
    else:
        raise ValueError(
            f"{meta.label} has no water-quality fetch path yet; samples are served through aquascope for USGS and "
            "the Water Quality Portal (United States). The archive carries no water-quality variables until Phase 3 "
            "(#188)."
        )

    samples = [r for r in recs if type(r).__name__ == "WaterQualitySample"]
    rows = [
        {"datetime": r.sample_datetime.isoformat(), "parameter": r.parameter, "value": float(r.value),
         "unit": r.unit or ""}
        for r in samples
    ]
    rows.sort(key=lambda r: (r["parameter"], r["datetime"]))
    rows = rows[: int(max_samples)]
    result: dict[str, Any] = {
        "source": source,
        "station_id": station_id,
        "agency": meta.agency,
        "license": meta.license,
        "attribution": meta.attribution,
        "fetch_note": note,
        "requested": {"start": start.isoformat(), "end": end.isoformat(), "years": window["years"],
                      "catalog_start": window["catalog_start"]},
    }
    if not rows:
        result.update({"n_samples": 0, "n_parameters": 0, "samples": [], "sample_counts": {},
                       "error": "The source returned no water-quality samples for this station in the window."})
        return result
    frame = pd.DataFrame(rows)
    frame["t"] = pd.to_datetime(frame["datetime"], errors="coerce", utc=True).dt.tz_localize(None)
    per: dict[str, dict[str, Any]] = {}
    for name, g in frame.groupby("parameter", sort=True):
        units = g["unit"].astype(str).replace("", pd.NA).dropna()
        unit = str(units.mode().iloc[0]) if not units.empty else ""
        vals = g["value"].astype(float)
        per[str(name)] = {
            "n": int(len(g)), "unit": unit,
            "start": _iso(g["t"].min()), "end": _iso(g["t"].max()),
            "min": _clean(float(vals.min())), "median": _clean(float(vals.median())), "max": _clean(float(vals.max())),
        }
    units_all = [p["unit"] for p in per.values() if p["unit"]]
    t0, t1 = frame["t"].min(), frame["t"].max()
    result.update({
        "n_samples": int(len(rows)),
        "n_parameters": len(per),
        "parameters": per,
        "sample_counts": {k: v["n"] for k, v in per.items()},
        "units": {k: v["unit"] for k, v in per.items()},
        "unit": max(set(units_all), key=units_all.count) if units_all else "",
        "start": _iso(t0), "end": _iso(t1),
        "years": round((t1 - t0).days / 365.25, 2) if pd.notna(t0) and pd.notna(t1) else None,
        "samples": rows,
        "methods": [],
    })
    return result


def _aridity_class(index: float | None) -> str | None:
    if index is None:
        return None
    if index < 0.05:
        return "hyper-arid"
    if index < 0.2:
        return "arid"
    if index < 0.5:
        return "semi-arid"
    if index < 0.65:
        return "dry sub-humid"
    return "humid"


#: GloFAS v4 grid spacing (degrees) as the Open-Meteo flood API serves it.
GLOFAS_CELL_DEG = 0.05
#: Cells either side of the site probed when snapping to a gauge (2 gives a 5 x 5 window, about 11 km each way).
GLOFAS_SNAP_WINDOW = 2
#: Years of daily discharge each probed cell is asked for: enough for a mean, light on the free API's quota.
GLOFAS_SNAP_YEARS = 3
#: A cell is comparable when its mean flow is within this factor of the gauge's mean flow.
GLOFAS_SNAP_FACTOR = 2.0


def snap_glofas_cell(
    lat: float, lon: float, gauge_mean_flow: float, *,
    window: int = GLOFAS_SNAP_WINDOW, factor: float = GLOFAS_SNAP_FACTOR, probe_years: int = GLOFAS_SNAP_YEARS,
    area_km2: float | None = None,
) -> dict[str, Any]:
    """Find a candidate GloFAS cell by flow magnitude, without claiming catchment equivalence.

    A coordinate or similar mean discharge does not establish that a model cell
    drains the gauge's catchment. Open-Meteo does not provide the model's upstream
    area or river topology here, so this diagnostic cannot verify comparability. All
    ``(2 * window + 1) ** 2`` cells are asked for in one request (the flood
    API takes lists of coordinates), each over the last ``probe_years``.

    Returns ``{"lat", "lon", "site_lat", "site_lon", "offset_km", "mean_flow",
    "gauge_mean_flow", "ratio", "comparable", "n_probed", "why"}``. The cell
    with the smallest log-ratio to the gauge's mean wins (the nearer one on a
    tie); ``flow_magnitude_matches`` reports the factor test. ``comparable`` remains
    False until an independent catchment match is available; fitting and cross-checking
    an unverified cell would create false corroboration.
    """
    import numpy as np

    target = float(gauge_mean_flow)
    base = {"site_lat": round(float(lat), 5), "site_lon": round(float(lon), 5), "gauge_mean_flow": _clean(target),
            "area_km2": _clean(float(area_km2)) if area_km2 is not None else None}
    if not (target > 0 and math.isfinite(target)):
        return {**base, "lat": None, "lon": None, "comparable": False, "n_probed": 0,
                "why": "no comparable model cell: the gauge has no positive mean flow to match a cell against."}
    lats, lons = [], []
    for i in range(-window, window + 1):
        for j in range(-window, window + 1):
            lats.append(round(float(lat) + i * GLOFAS_CELL_DEG, 4))
            lons.append(round(float(lon) + j * GLOFAS_CELL_DEG, 4))
    end = datetime.now(timezone.utc).date() - timedelta(days=7)
    start = end - timedelta(days=int(probe_years * 365.25))
    flood = build_collector("openmeteo", mode="flood")
    raw = flood.fetch_raw(latitude=",".join(map(str, lats)), longitude=",".join(map(str, lons)),
                          start_date=start.isoformat(), end_date=end.isoformat(), daily=["river_discharge"])
    answers = raw if isinstance(raw, list) else [raw]
    cells: dict[tuple[float, float], dict[str, Any]] = {}
    for k, ans in enumerate(answers):
        if not isinstance(ans, dict):
            continue
        q = [v for v in (ans.get("daily") or {}).get("river_discharge") or [] if isinstance(v, (int, float))]
        if not q:
            continue
        clat = float(ans.get("latitude", lats[k] if k < len(lats) else lat))
        clon = float(ans.get("longitude", lons[k] if k < len(lons) else lon))
        key = (round(clat, 4), round(clon, 4))
        if key in cells:
            continue  # two probe points in one cell
        mean = float(np.mean(q))
        if mean <= 0:
            continue
        cells[key] = {"lat": key[0], "lon": key[1], "mean_flow": mean,
                      "offset_km": _haversine_km(float(lat), float(lon), key[0], key[1])}
    if not cells:
        return {**base, "lat": None, "lon": None, "comparable": False, "n_probed": len(lats),
                "why": "no comparable model cell: GloFAS returned no discharge around the site."}
    best = min(cells.values(), key=lambda c: (abs(math.log(c["mean_flow"] / target)), c["offset_km"]))
    ratio = best["mean_flow"] / target
    ok = (1.0 / factor) <= ratio <= factor
    where = (f"the cell at {best['lat']:.3f}, {best['lon']:.3f} ({best['offset_km']:.1f} km from the gauge)"
             if best["offset_km"] >= 0.5 else "the gauge's own cell")
    why = (f"{where} has the mean flow closest to the gauge's ({_fmt_q(best['mean_flow'])} against "
           f"{_fmt_q(target)} m3/s, ratio {ratio:.2f}) among {len(cells)} cells within "
           f"{window * GLOFAS_CELL_DEG:.2f} degrees")
    why = (f"no comparable model cell verified: {why}. "
           + ("Similar mean flow does not establish a shared catchment. " if ok else
              f"The mean-flow ratio is outside the factor {factor:g} allowed. ")
           + "The model upstream area and river-network match are unavailable; the cross-check is skipped.")
    return {**base, "lat": best["lat"], "lon": best["lon"], "offset_km": round(best["offset_km"], 2),
            "mean_flow": _clean(round(best["mean_flow"], 4)), "ratio": round(ratio, 3), "comparable": False,
            "flow_magnitude_matches": ok, "catchment_match": "unverified",
            "n_probed": len(cells), "why": why}


def _fmt_q(x: float) -> str:
    return f"{x:,.3g}" if abs(x) < 100 else f"{x:,.0f}"


def anywhere(lat: float, lon: float, *, years: int = 10, match_mean_flow: float | None = None,
             area_km2: float | None = None) -> dict[str, Any]:
    """The "hydrology of anywhere" card: ERA5 climate + FAO-56 ET0 + GloFAS modelled discharge for a point.

    Uses Open-Meteo (keyless, CORS-enabled) through the OpenMeteo collector,
    so it works from the browser worker too. Returns JSON only.

    ``match_mean_flow`` (m3/s) is a gauge's mean flow: the GloFAS cell is then
    snapped to the cell around the point whose mean flow matches it
    (:func:`snap_glofas_cell`), and ``glofas.cell`` records which one and
    why. When no cell is within tolerance, ``glofas`` carries
    ``comparable: False`` and the note, and no model frequency fit is made,
    so a cross-check gate is skipped with that note instead of comparing a
    tributary with the gauge's river. ``area_km2`` is recorded with the cell.
    """
    end = datetime.now(timezone.utc).date() - timedelta(days=7)  # ERA5 lags a few days
    start = end - timedelta(days=int(years * 365.25))
    out: dict[str, Any] = {
        "latitude": round(float(lat), 5),
        "longitude": round(float(lon), 5),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "years": years,
        "methods": [],
        "notes": [],
    }

    weather = build_collector("openmeteo", mode="weather")
    try:
        raw = weather.fetch_raw(
            latitude=lat, longitude=lon, start_date=start.isoformat(), end_date=end.isoformat(),
            daily=["precipitation_sum", "temperature_2m_mean", "et0_fao_evapotranspiration"],
        )
        daily = raw.get("daily", {})
        idx = pd.to_datetime(daily.get("time", []))
        p = pd.Series(daily.get("precipitation_sum", []), index=idx, dtype="float64")
        t = pd.Series(daily.get("temperature_2m_mean", []), index=idx, dtype="float64")
        et0 = pd.Series(daily.get("et0_fao_evapotranspiration", []), index=idx, dtype="float64")
        annual_p = p.resample("YS").sum(min_count=300)
        annual_et0 = et0.resample("YS").sum(min_count=300)
        monthly_p = p.groupby(p.index.month).mean() * 30.44
        monthly_et0 = et0.groupby(et0.index.month).mean() * 30.44
        mean_p = float(annual_p.dropna().mean()) if annual_p.notna().any() else None
        mean_et0 = float(annual_et0.dropna().mean()) if annual_et0.notna().any() else None
        aridity = (mean_p / mean_et0) if (mean_p is not None and mean_et0) else None
        out["climate"] = {
            "source": "ERA5 via Open-Meteo",
            "precipitation_mm_per_year": _clean(mean_p),
            "et0_mm_per_year": _clean(mean_et0),
            "temperature_mean_c": _clean(float(t.mean())) if len(t) else None,
            "aridity_index": _clean(aridity),
            "aridity_class": _aridity_class(aridity),
            "monthly_precipitation_mm": [_clean(float(monthly_p.get(m, float("nan")))) for m in range(1, 13)],
            "monthly_et0_mm": [_clean(float(monthly_et0.get(m, float("nan")))) for m in range(1, 13)],
            "annual_precipitation": {
                "year": [int(y) for y in annual_p.dropna().index.year],
                "mm": [_clean(float(v)) for v in annual_p.dropna().values],
            },
            "wettest_day_mm": _clean(float(p.max())) if len(p) else None,
        }
        out["methods"].extend([METHODS["era5"], METHODS["fao56"]])
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"ERA5 climate unavailable: {exc}")

    flood = build_collector("openmeteo", mode="flood")
    q_lat, q_lon, cell = lat, lon, None
    if match_mean_flow is not None:
        try:
            cell = snap_glofas_cell(lat, lon, float(match_mean_flow), area_km2=area_km2)
        except Exception as exc:  # noqa: BLE001
            cell = {"comparable": False, "lat": None, "lon": None,
                    "why": f"no comparable model cell: the neighbourhood probe failed ({exc})."}
        if not cell.get("comparable"):
            out["glofas"] = {"source": "GloFAS v4 (modelled) via Open-Meteo", "modelled": True,
                             "comparable": False, "note": cell["why"], "cell": cell}
            out["notes"].append(f"GloFAS cross-check: {cell['why']}")
            flood = None
        else:
            q_lat, q_lon = cell["lat"], cell["lon"]
    try:
        # GloFAS goes back to 1984 and is cheap: ask for at least 20 years so
        # the (indicative) flood frequency has enough complete years.
        flood_start = end - timedelta(days=int(max(years, 20) * 365.25))
        raw = flood.fetch_raw(latitude=q_lat, longitude=q_lon, start_date=flood_start.isoformat(),
                              end_date=end.isoformat(), daily=["river_discharge"]) if flood is not None else {}
        daily = raw.get("daily", {})
        idx = pd.to_datetime(daily.get("time", []))
        q = pd.Series(daily.get("river_discharge", []), index=idx, dtype="float64").dropna()
        if len(q):
            summary = analyze_series(q, "discharge", "m3/s")
            summary.pop("series", None)
            summary.pop("methods", None)
            summary["source"] = "GloFAS v4 (modelled) via Open-Meteo"
            summary["modelled"] = True
            if cell is not None:
                summary["comparable"] = True
                summary["cell"] = cell
            out["glofas"] = summary
            out["notes"].append(
                "GloFAS discharge is a model output for the grid cell (about 5 km), not a gauge reading; "
                "return levels from it are indicative only."
                + (f" Cell snapped to the gauge: {cell['why']}" if cell is not None else "")
            )
            out["methods"].append(METHODS["glofas"])
            if "ffa" in summary:
                out["methods"].extend([METHODS["gev_lmoments"], METHODS["lp3"]])
    except Exception as exc:  # noqa: BLE001
        out["notes"].append(f"GloFAS discharge unavailable: {exc}")

    out["attribution"] = (
        "Open-Meteo.com (CC BY 4.0); ERA5 and GloFAS: Copernicus Climate Change and Emergency Management Services."
    )
    return out


def to_csv(result: dict[str, Any], *, series: pd.Series | None = None) -> str:
    """Export the full observed series when supplied; never silently export a decimated plot.

    Pass ``store['series']`` from :func:`analyze_station` to retain every original
    timestamp and value. Small legacy result-only calls export their daily chart series.
    """
    unit = result.get("unit", "")
    if series is not None:
        name = f"{result.get('variable', 'value')}_{unit}".replace("/", "_per_")
        observed = series.dropna()
        return pd.DataFrame({"date": [t.isoformat() for t in observed.index],
                             name: observed.to_numpy()}).to_csv(index=False)
    if result.get("series_downsampled"):
        raise ValueError("The plotting series is downsampled. Pass the full stored series to export observations.")
    series = result.get("series") or {"t": [], "v": []}
    lines = [f"date,{result.get('variable', 'value')}_{unit}".replace("/", "_per_")]
    lines += [f"{t},{'' if v is None else v}" for t, v in zip(series["t"], series["v"])]
    return "\n".join(lines) + "\n"


# ── reconnaissance ──────────────────────────────────────────────────────────
# What exists at a place, and what that supports, before any analysis runs.
# The catalog gives the record spans (no agency call), BasinATLAS the
# catchment, the similarity search the donors; aquascope.methods turns them
# into the sufficiency table. Same function behind `aquascope assess`, the
# MCP tool, the Analyst tool and the Explorer card.

#: Variables a method in the registry can consume.
RECORD_VARIABLES = ("discharge", "water_level", "precipitation", "groundwater_level", "water_quality")
#: Sources whose live feed is a short window, whatever the catalog span says.
SERVED_WINDOW = {"pegelonline": "the last 31 days", "ireland_opw": "the last month"}
_NEAR_CANDIDATES = 400
_MAX_STATIONS_LISTED = 25
_DONOR_K = 10
_STALE_AFTER_YEARS = 5


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _span_years(start: Any, end: Any, today: date) -> float | None:
    """Record length in years from the catalog span; an open end runs to today."""
    s = _parse_date(start)
    if s is None:
        return None
    e = _parse_date(end) or today
    return max(0.0, round((e - s).days / 365.25, 1))


def _station_entry(row: dict[str, Any], lat: float, lon: float, today: date) -> dict[str, Any]:
    return {
        "source": row.get("source"),
        "station_id": row.get("station_id"),
        "name": row.get("name"),
        "river": row.get("river"),
        "distance_km": round(_haversine_km(lat, lon, float(row["latitude"]), float(row["longitude"])), 1),
        "latitude": round(float(row["latitude"]), 5),
        "longitude": round(float(row["longitude"]), 5),
        "variables": [v for v in (row.get("variables") or []) if v],
        "period_start": row.get("period_start"),
        "period_end": row.get("period_end"),
        "years": _span_years(row.get("period_start"), row.get("period_end"), today),
        "url": row.get("url"),
    }


def _probe_span(st: dict[str, Any], variable: str) -> dict[str, Any] | None:
    """The record span of a catalog station found by fetching its record: ``{"period_start", "period_end",
    "years", "span_source": "probed"}``, or None when nothing (or less than a year) came back."""
    if not can_fetch(str(st["source"])):
        return {"unfetchable": True}
    try:
        got = fetch_series(str(st["source"]), str(st["station_id"]), variable=variable)
    except Exception:  # noqa: BLE001 - a probe that fails leaves the station unspanned
        return None
    s = got.get("series") if isinstance(got, dict) else None
    if s is None or not len(s):
        return None
    s = s.dropna()
    if not len(s):
        return None
    start, end = s.index.min(), s.index.max()
    years = round((end - start).days / 365.25, 1)
    if years < 1:
        return None
    return {"period_start": start.strftime("%Y-%m-%d"), "period_end": end.strftime("%Y-%m-%d"), "years": years,
            "span_source": "probed"}


def _label(st: dict[str, Any]) -> str:
    name = st.get("name") or st.get("station_id")
    return f"{name} ({st['source']}/{st['station_id']})"


#: The degree of regulation (BasinATLAS, % of annual flow a reservoir can hold) at or above which the catchment
#: counts as regulated and the methods sensitive to regulation turn marginal (#376). An aquascope choice to flag
#: substantial regulation, not a published threshold; small farm dams stay below it.
REGULATION_DOR_PCT = 10.0


def _catchment_subset(desc: dict[str, Any]) -> dict[str, Any]:
    """The few catchment facts the sufficiency table and a card need, from describe_catchment."""
    sb = desc.get("sub_basin") or {}
    attrs = desc.get("attributes") or {}

    def value(key: str) -> Any:
        entry = attrs.get(key)
        return entry.get("value") if isinstance(entry, dict) else entry

    up_area = attrs.get("upstream_area_km2")
    if not isinstance(up_area, (int, float)):
        up_area = sb.get("up_area")
    area = attrs.get("area_km2") if isinstance(attrs.get("area_km2"), (int, float)) else up_area
    return {
        "hybas_id": sb.get("hybas_id"),
        "area_km2": _clean(float(area)) if isinstance(area, (int, float)) else None,
        "upstream_area_km2": _clean(float(up_area)) if isinstance(up_area, (int, float)) else None,
        "n_sub_basins": (desc.get("upstream") or {}).get("n_sub_basins"),
        "elevation_m": value("elevation_m"),
        "precipitation_mm_yr": value("precipitation_mm_yr"),
        "aridity": value("aridity_index"),
        "dams": value("degree_of_regulation_pct"),
        "snow_cover_pct": value("snow_cover_pct"),
        "source": "BasinATLAS (HydroATLAS v1.0)",
    }


#: A local copy of the Archive dataset, if you have one (#375). Point this at it and :func:`assess_site` reads
#: each chosen station's daily values from ``<dir>/obs/<variable>/<source>/<station_id>.csv.gz`` to fill the
#: quality half of its :class:`~aquascope.methods.SiteContext`. Left unset, nothing is read from disk; the
#: record is judged on its catalog span unless the Hugging Face read below is turned on.
ARCHIVE_MIRROR_ENV = "AQUASCOPE_ARCHIVE_DIR"

#: Opt-in read of the same files from the Archive dataset on Hugging Face (#375 follow-up). ``1`` (or
#: ``true``/``yes``/``on``) lets :func:`assess_site` fetch each chosen station's file from the Hub when no local
#: mirror holds it; ``assess_site(archive_hub=True)`` and ``aquascope assess --archive-hub`` do the same for one
#: call. Off by default, so the default reconnaissance stays offline and as fast as the catalog.
ARCHIVE_HUB_ENV = "AQUASCOPE_ARCHIVE_HUB"

#: Seconds one Hub read may take before the record is judged on its catalog span instead.
_HUB_TIMEOUT_S = 30.0


def _archive_hub_on(archive_hub: bool | None = None) -> bool:
    """Whether the Hub read is on: the caller's choice when given, else :data:`ARCHIVE_HUB_ENV`."""
    if archive_hub is not None:
        return bool(archive_hub)
    return os.environ.get(ARCHIVE_HUB_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_archived(data: bytes, where: str) -> tuple[pd.Series, pd.Series] | None:
    """An Archive ``.csv.gz`` as (daily values, quality per day), or None when it does not parse.

    Shared by the local mirror and the Hub read so both give the same record for the same file.
    """
    from aquascope.archive.observations import read_csv_gz

    try:
        value, quality = read_csv_gz(data, include_quality=True)  # type: ignore[misc]
    except Exception:  # noqa: BLE001 - a corrupt file is the same as a missing one here
        logger.info("archive file unreadable: %s", where, exc_info=True)
        return None
    return value, quality


def _mirror_series(
    source: str,
    station_id: str,
    variable: str,
    root: str | os.PathLike[str] | None = None,
) -> tuple[pd.Series, pd.Series] | None:
    """One station's archived daily values from a local mirror, or None when the mirror does not hold them.

    The layout is the Archive dataset's own (``obs/<variable>/<source>/<station_id>.csv.gz``), so an
    extracted Zenodo snapshot or a downloaded copy of the Hugging Face dataset both work. Only a local file
    is read: this function never makes an HTTP request.
    """
    directory = root if root is not None else os.environ.get(ARCHIVE_MIRROR_ENV)
    if not directory:
        return None
    from aquascope.archive.observations import obs_path

    path = obs_path(Path(directory), variable, source, station_id)
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return _parse_archived(data, str(path))


def _hub_url(source: str, station_id: str, variable: str) -> str:
    """The station's file in the Archive dataset on Hugging Face, in the same layout as a local mirror."""
    from aquascope.archive.catalog import catalog_url
    from aquascope.archive.observations import obs_path

    return catalog_url(filename=obs_path(Path(), variable, source, station_id).as_posix())


def _hub_series(source: str, station_id: str, variable: str) -> tuple[pd.Series, pd.Series] | None:
    """One station's archived daily values read from the Archive on Hugging Face, or None when it has none.

    Only mirrored stations have a file, a small share of the catalogue, so a 404 is the common answer and means
    "not mirrored"; any other failure is treated the same way: the reconnaissance never fails on the Hub. Uses
    ``urllib`` like :func:`aquascope.archive.observations.fetch_archived_series`, so it also runs in the
    Explorer's browser worker.
    """
    import urllib.error
    import urllib.request

    url = _hub_url(source, station_id, variable)
    try:
        with urllib.request.urlopen(url, timeout=_HUB_TIMEOUT_S) as resp:  # noqa: S310 - fixed https host
            data = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            logger.info("archive hub read failed for %s: HTTP %s", url, exc.code)
        return None
    except Exception as exc:  # noqa: BLE001 - the Hub is an opt-in extra, never a hard dependency
        logger.info("archive hub read failed for %s: %s", url, exc)
        return None
    return _parse_archived(data, url)


def record_quality_half(
    series: pd.Series,
    variable: str,
    *,
    quality: pd.Series | None = None,
    station_id: str | None = None,
) -> dict[str, Any]:
    """The quality half of a :class:`~aquascope.methods.SiteContext` for one observed record (#375).

    Reuses :func:`aquascope.analysis.quality.assess_quality` for the three quality measures and
    :func:`aquascope.analysis.changepoint.pettitt_test` on annual means for the change point:

    - ``completeness``: share of the daily calendar between the first and last finite observation that carries a
      finite value. The calendar is daily because the catalog and the Archive both report daily values; an
      observation-only series has no holes by construction, so the calendar is what makes a gap visible.
    - ``longest_gap_days``: the number of days the longest outage is missing, taken straight from the record's
      own index: the largest step between consecutive observations minus one, so a daily record with no
      missing day is 0 and a six-day outage is 6. ``assess_quality`` only reports intervals exceeding
      three times the station's normal sampling interval.
    - ``flagged_fraction``: share of observations whose ``quality`` flag is provisional or suspect; 0.0
      when ``quality`` is not given.
    - ``change_points``: the year of a Pettitt shift in the calendar years' means, when there is one. A
      year's mean enters the test only when 330 of its days carry a value, the rule
      :data:`aquascope.paint.MIN_DAYS` applies to a complete year: the mean of a partial year is the mean of
      part of a season, so a test over those can report a shift in the record's coverage instead.

    ``quality`` is the flag Series the Archive stores next to each value, aligned with ``series``. All four
    values are plain JSON-safe Python numbers and lists. An empty record returns zeros rather than raising,
    because a mirror can hold an empty file; an index that cannot be read as dates raises ``ValueError``.
    """
    empty = {"completeness": 0.0, "longest_gap_days": 0, "flagged_fraction": 0.0, "change_points": []}
    if series is None or len(series) == 0:
        return empty

    import numpy as np

    from aquascope.analysis.quality import assess_quality

    raw = pd.Series(series)
    if not isinstance(raw.index, pd.DatetimeIndex) and not all(
        isinstance(x, (str, datetime, date, pd.Timestamp)) for x in raw.index
    ):
        raise ValueError(f"{variable} record needs a DatetimeIndex, got {type(raw.index).__name__}")
    try:
        index = pd.DatetimeIndex(pd.to_datetime(raw.index, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{variable} record has dates that cannot be parsed: {exc}") from exc
    if index.tz is not None:
        index = index.tz_localize(None)

    values = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    observed = pd.DataFrame({
        "station_id": station_id or variable, "reading_datetime": index, "parameter": variable, "value": values,
    })
    if quality is not None and len(quality) == len(index):
        observed["quality"] = pd.Series(quality).to_numpy(dtype=object)
    # Keep the flag from the same row as the first usable reading at each timestamp.
    observed = observed.loc[np.isfinite(values)].drop_duplicates("reading_datetime").sort_values("reading_datetime")
    if observed.empty:
        return empty

    # Daily coverage counts calendar days, while quality flags below describe
    # the original observations (including multiple readings on one day).
    s = observed.set_index("reading_datetime")["value"]
    day_values = s.groupby(s.index.normalize()).last()
    start, end = day_values.index.min(), day_values.index.max()
    daily = day_values.reindex(pd.date_range(start, end, freq="D"))
    calendar_report = assess_quality(pd.DataFrame({"value": daily.to_numpy(dtype=float)}))
    completeness = round(float(calendar_report.completeness_pct) / 100.0, 4)

    report = assess_quality(observed)
    # Count missing calendar days even when the interval is below the quality report's gap threshold.
    steps = day_values.index.to_series().diff().dropna()
    longest_gap = int(steps.max().days) - 1 if len(steps) else 0
    flagged_count = report.quality_counts.get("provisional", 0) + report.quality_counts.get("suspect", 0)
    flagged = round(float(flagged_count) / report.n_records, 4) if report.n_records else 0.0

    # A year's mean is the year's, not its observed months': a year counts only when at least 330 of its
    # days carry a value, as the map's painting requires of a complete year (#375).
    from aquascope.paint import MIN_DAYS

    annual_means = daily.resample("YS").mean()
    annual = annual_means[daily.resample("YS").count() >= MIN_DAYS].dropna()
    points: list[int] = []
    if len(annual) >= 4:
        from aquascope.analysis.changepoint import pettitt_test

        change = pettitt_test(pd.Series(annual.to_numpy(dtype=float), index=annual.index))
        if change is not None and change.timestamp is not None:
            points = [int(pd.Timestamp(change.timestamp).year)]

    return {
        "completeness": completeness,
        "longest_gap_days": longest_gap,
        "flagged_fraction": flagged,
        "change_points": points,
    }


def assess_site(
    lat: float,
    lon: float,
    *,
    radius_km: float = 50.0,
    problem: str | None = None,
    return_period: float | None = None,
    area_km2: float | None = None,
    donors: int | None = None,
    change_points: list[int] | None = None,
    probe_km: float = 0.0,
    archive_hub: bool | None = None,
) -> dict[str, Any]:
    """What can be answered at a place: the gauges in reach, the catchment, and what the record supports.

    Reads the published station catalog only (true catalog spans, no agency
    call), asks BasinATLAS for the catchment and the similarity search for
    donors, builds a :class:`aquascope.methods.SiteContext` and returns the
    sufficiency table for every method (or those for one ``problem``), each
    row carrying the station it would use. ``area_km2`` and ``donors`` let a
    caller that already knows them (the Explorer page holds both) skip those
    lookups. ``change_points`` (years a change-point test found inside the
    record, :func:`aquascope.advanced.change_points`) demote the methods that
    assume stationarity to marginal (#376); a regulated or snowy catchment
    (BasinATLAS) does the same for the methods sensitive to it. Everything
    returned is plain JSON.

    ``probe_km`` (off by default) lets the reconnaissance fetch the record of a station within that distance
    whose span the catalog does not know (the two nearest at most), instead of dropping a gauge that may sit at
    the site: the Studio's Scout sets it, because a BOM or ANA gauge at 0 km with a long record is common and
    was being ignored.

    The quality half of the context (#375) comes from a local copy of the Archive dataset when
    ``AQUASCOPE_ARCHIVE_DIR`` points at one: :func:`record_quality_half` reads each chosen station's daily
    values and reports completeness, longest gap, flagged fraction and Pettitt change points per variable.
    Without a mirror those fields stay empty and the judgement uses the catalog span alone; no observation is
    fetched, so the default path never calls an agency and stays as fast as the catalog.

    ``archive_hub=True`` (or ``AQUASCOPE_ARCHIVE_HUB=1``; ``None``, the default, reads that variable) opts in to
    reading the same per-station files from the Archive dataset on Hugging Face for the stations no local mirror
    holds: no download of the whole dataset, never an agency call. A station the Archive does not mirror (a 404),
    a failed read or an unreadable file keeps the metadata-only note.

    Returns ``{"point", "stations", "catchment", "context", "sufficiency", "notes"}``.
    """
    from aquascope.archive.catalog import load_stations, search_stations
    from aquascope.methods import METHODS, SiteContext, sufficiency_table

    lat, lon = float(lat), float(lon)
    radius_km = float(radius_km)
    known_problems = sorted({p for m in METHODS.values() for p in m.problems})
    if problem is not None and problem not in known_problems:
        raise ValueError(f"unknown problem {problem!r}; one of {known_problems}")
    notes: list[str] = []
    today = datetime.now(timezone.utc).date()

    # ── inventory: the nearest catalog stations, true spans, honest distances
    rows = load_stations()
    nearby = [
        _station_entry(r, lat, lon, today)
        for r in search_stations(rows, near=(lat, lon), limit=_NEAR_CANDIDATES)
        if r.get("latitude") is not None and r.get("longitude") is not None
    ]
    nearby.sort(key=lambda s: s["distance_km"])
    within = [s for s in nearby if s["distance_km"] <= radius_km]

    years_by: dict[str, float] = {}
    resolution_by: dict[str, str] = {}
    station_by: dict[str, dict[str, Any]] = {}
    unspanned: dict[str, dict[str, Any]] = {}
    for st in within:
        for var in st["variables"]:
            if var not in RECORD_VARIABLES or var in station_by:
                continue
            if st["years"] is None:
                unspanned.setdefault(var, st)
                continue
            years_by[var] = st["years"]
            resolution_by[var] = "daily"
            station_by[var] = st
    # Only the variables a method in the table consumes deserve a "nearest gauge is too far" note.
    wanted = {m.variable for m in METHODS.values() if m.variable and (problem is None or problem in m.problems)}
    if probe_km > 0:
        probed = 0
        for var in [v for v in RECORD_VARIABLES if v in unspanned and v in wanted]:
            st = unspanned[var]
            if st["distance_km"] > probe_km or probed >= 2:
                continue
            probed += 1
            span = _probe_span(st, var)
            st["probed"] = True
            if span is not None and span.get("unfetchable"):
                st["fetchable"] = False
                notes.append(f"{_label(st)} measures {var.replace('_', ' ')} {st['distance_km']:g} km from the site, "
                             f"but AquaScope cannot fetch {st['source']} records yet and the catalog has no record "
                             f"span; the agency may hold a usable record, which can be attached as a table.")
                continue
            if span is None:
                notes.append(f"{_label(st)} measures {var.replace('_', ' ')}; the catalog has no record span and "
                             "fetching its record returned nothing usable.")
                continue
            st.update(span)
            del unspanned[var]
            years_by[var] = st["years"]
            resolution_by[var] = "daily"
            station_by[var] = st
            notes.append(f"{_label(st)}: the catalog has no record span for it, so its record was fetched: "
                         f"{st['years']:g} years of {var.replace('_', ' ')}, {st['period_start']} to "
                         f"{st['period_end']}.")
    for var in RECORD_VARIABLES:
        if var in station_by or var not in wanted:
            continue
        if var in unspanned:
            st = unspanned[var]
            if st.get("probed"):
                continue          # the probe already said what it found
            notes.append(f"{_label(st)} measures {var.replace('_', ' ')} but the catalog has no record span for it; "
                         "not counted.")
            continue
        farther = next((s for s in nearby if var in s["variables"] and s["years"] is not None), None)
        if within and farther is not None and farther["distance_km"] > radius_km:
            notes.append(
                f"Nearest {var.replace('_', ' ')} gauge is {_label(farther)} at {farther['distance_km']:,.0f} km, "
                f"beyond the {radius_km:g} km radius; not counted."
            )
    if not within:
        if nearby:
            notes.append(f"No catalog gauge within {radius_km:g} km; the nearest is {_label(nearby[0])} at "
                         f"{nearby[0]['distance_km']:,.0f} km.")
        else:
            notes.append("No catalog gauge near this point.")
    if years_by:
        notes.append("Record resolution is not in the catalog; daily is assumed for every variable.")
    used: dict[tuple[str, str], list[str]] = {}
    for var, st in station_by.items():
        used.setdefault((st["source"], st["station_id"]), []).append(var)
    for key, vars_ in used.items():
        st = station_by[vars_[0]]
        what = " and ".join(v.replace("_", " ") for v in vars_)
        window = SERVED_WINDOW.get(st["source"])
        if window:
            notes.append(f"{_label(st)} lists {st['years']:g} years of {what} but the source serves only {window}; "
                         "a computed answer will not see the full span.")
        if st["years"] < 2:
            notes.append(f"The catalog span for {_label(st)} is only {st['years']:g} yr; suspiciously short, the "
                         "agency may hold more.")
        end = _parse_date(st["period_end"])
        if end is not None and (today - end).days > _STALE_AFTER_YEARS * 365:
            notes.append(f"The {what} record at {_label(st)} ends in {end.year}.")

    # ── the quality half (#375): a local Archive mirror is read, then (opt-in) the Archive on Hugging Face;
    #    without either the record is metadata-only
    completeness_by: dict[str, float] = {}
    longest_gap_by: dict[str, int] = {}
    flagged_by: dict[str, float] = {}
    record_change_points: dict[str, list[int]] = {}
    mirrored: list[str] = []
    read_from: dict[str, str] = {}
    metadata_only: list[str] = []
    mirror_root = os.environ.get(ARCHIVE_MIRROR_ENV)
    hub = _archive_hub_on(archive_hub)
    for var, st in station_by.items():
        got = _mirror_series(str(st["source"]), str(st["station_id"]), var)
        read_from[var] = "local Archive mirror"
        if got is None and hub:
            got = _hub_series(str(st["source"]), str(st["station_id"]), var)
            read_from[var] = "Archive on Hugging Face"
        if got is None:
            metadata_only.append(var)
            continue
        try:
            half = record_quality_half(got[0], var, quality=got[1],
                                       station_id=f"{st['source']}/{st['station_id']}")
        except Exception:  # noqa: BLE001 - an unreadable record keeps the metadata-only judgement
            logger.info("quality half failed for %s/%s/%s", st["source"], st["station_id"], var, exc_info=True)
            metadata_only.append(var)
            continue
        mirrored.append(var)
        completeness_by[var] = half["completeness"]
        longest_gap_by[var] = half["longest_gap_days"]
        flagged_by[var] = half["flagged_fraction"]
        record_change_points[var] = list(half["change_points"])
    for var in mirrored:
        day_word = "day" if longest_gap_by[var] == 1 else "days"
        line = (f"{var.replace('_', ' ').capitalize()} record ({read_from[var]}): "
                f"{completeness_by[var]:.1%} of the days between its first and last observation carry a value, "
                f"at most {longest_gap_by[var]:,} {day_word} missing in one gap, "
                f"{flagged_by[var]:.1%} flagged provisional or suspect")
        if record_change_points[var]:
            line += ", change point in " + ", ".join(str(y) for y in record_change_points[var])
        notes.append(line + ".")
    if metadata_only:
        names = ", ".join(v.replace("_", " ") for v in metadata_only)
        if mirror_root:
            why = f"the local Archive mirror at {mirror_root} holds no usable file for it"
        else:
            why = f"no local Archive mirror is configured (set {ARCHIVE_MIRROR_ENV})"
        if hub:
            why += ", and the Archive on Hugging Face has no usable file for it"
        else:
            why += f" and the Hugging Face read is off (set {ARCHIVE_HUB_ENV}=1 to turn it on)"
        notes.append(f"Record quality was not assessed for {names}: {why}; "
                     "the judgement uses the catalog span only.")

    # ── catchment (BasinATLAS), unless the caller already knows the area
    catchment: dict[str, Any]
    if area_km2 is not None:
        catchment = {"area_km2": _clean(float(area_km2)), "upstream_area_km2": _clean(float(area_km2)),
                     "source": "caller"}
        notes.append("Catchment area supplied by the caller; BasinATLAS was not consulted.")
    else:
        from aquascope.mcp_server import describe_catchment

        desc = describe_catchment(lat, lon)
        if desc.get("error"):
            catchment = {"error": str(desc["error"])}
            notes.append(f"Catchment not described: {desc['error']}")
        else:
            catchment = _catchment_subset(desc)
    ctx_area = catchment.get("upstream_area_km2") or catchment.get("area_km2")

    # ── donors for the regionalisation path
    ctx_donors: int | None
    if donors is not None:
        ctx_donors = int(donors)
        notes.append("Donor count supplied by the caller.")
    else:
        from aquascope.mcp_server import similar_basins

        sim = similar_basins(lat=lat, lon=lon, k=_DONOR_K)
        if sim.get("error"):
            ctx_donors = None
            notes.append(f"Donor search not available: {sim['error']}")
        else:
            ctx_donors = len(sim.get("stations") or [])
            pool = sim.get("n_candidates")
            if isinstance(pool, int):
                notes.append(f"{ctx_donors} donor gauges from a pool of {pool:,} gauged catchments.")

    # ── point products: the ERA5 / GloFAS path applies to any point on land
    available = {"glofas", "temperature", "forcing", "gcms>=3"}
    notes.append("ERA5 temperature and forcing and GloFAS discharge are assumed reachable for any point on land "
                 "(Open-Meteo); not checked here.")
    notes.append("CMIP6 change factors: seven HighResMIP models through the Open-Meteo Climate API (1950-2050, one "
                 "high-emission pathway), assumed reachable; not checked here.")
    dams = catchment.get("dams")
    if isinstance(dams, (int, float)) and dams >= REGULATION_DOR_PCT:
        available.add("regulation")
        notes.append(f"Reservoirs regulate the catchment (degree of regulation {dams:g}% in BasinATLAS): the methods "
                     "sensitive to regulation are marginal here.")
    snow = catchment.get("snow_cover_pct")
    if isinstance(snow, (int, float)) and snow >= 10:
        available.add("snow")
        notes.append(f"Snow covers {snow:g}% of the catchment in an average year (BasinATLAS): the methods sensitive "
                     "to snow are marginal here, and the catchment model adds a snow store.")
    if change_points:
        notes.append("Change points found inside the record: " + ", ".join(str(int(y)) for y in change_points)
                     + "; the methods that assume stationarity are marginal here.")

    ctx_change_points = dict(record_change_points)
    if change_points:
        # Years the caller knows for the site as a whole, not tied to one variable.
        ctx_change_points[""] = [int(y) for y in change_points]
    ctx = SiteContext(
        years_by_variable=years_by,
        resolution_by_variable=resolution_by,
        area_km2=float(ctx_area) if isinstance(ctx_area, (int, float)) else None,
        return_period=float(return_period) if return_period is not None else None,
        donors=ctx_donors,
        available=available,
        change_points=ctx_change_points,
        completeness_by_variable=completeness_by,
        longest_gap_days=longest_gap_by,
        flagged_fraction=flagged_by,
    )
    if ctx.ungauged:
        notes.append(f"No gauge with a usable record within {radius_km:g} km: at-site methods are not defensible; "
                     "what remains is the regionalisation path (similar_basins, regionalize_signatures) and the "
                     "GloFAS cross-check.")

    # ── the table, each row with the station it would use
    longest = max(years_by, key=years_by.get) if years_by else None
    table = sufficiency_table(ctx, problem=problem)
    for row in table:
        pre = METHODS[row["method"]]
        st = None
        if pre.variable is not None:
            st = station_by.get(pre.variable)
        elif pre.min_years is not None and not pre.ungauged and longest is not None:
            st = station_by[longest]
        row["station"] = {"source": st["source"], "station_id": st["station_id"]} if st else None

    # The nearest few, plus the station each variable's span came from: at a dense site the well that gives
    # ``years_by_variable.groundwater_level`` can be the 30th nearest, and a playbook reading the context would
    # otherwise select a branch whose station is not in the list.
    listed = within[:_MAX_STATIONS_LISTED]
    keys = {(s["source"], s["station_id"]) for s in listed}
    for st in station_by.values():
        if (st["source"], st["station_id"]) not in keys:
            listed.append(st)
            keys.add((st["source"], st["station_id"]))

    return {
        "point": {"lat": round(lat, 5), "lon": round(lon, 5)},
        "stations": listed,
        "catchment": catchment,
        "context": {
            "years_by_variable": years_by,
            "resolution_by_variable": resolution_by,
            "area_km2": ctx.area_km2,
            "return_period": ctx.return_period,
            "donors": ctx.donors,
            "completeness_by_variable": completeness_by,
            "longest_gap_days": longest_gap_by,
            "flagged_fraction": flagged_by,
            "change_points": record_change_points,
            "available": sorted(available),
            "ungauged": ctx.ungauged,
        },
        "sufficiency": table,
        "notes": notes,
    }
