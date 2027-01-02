"""Optional hydrological analysis for the QGIS plugin.

The catalog and observation features do not need the aquascope package.
These helpers import ``aquascope.api`` only when an analysis is run, so
QGIS's bundled Python can keep using the plugin without extra installs.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
from datetime import date, datetime
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

BASE_URL = "https://huggingface.co/datasets/Rekin226/aquascope-gauges/resolve/main/"
EXPLORER_URL = "https://rekin226-aquascope-explorer.static.hf.space/"

TIMEOUT_SECONDS = 30
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024

FLOOD_METHODS = ("gev", "lp3", "gumbel", "gev_lmoments", "gpd")
TREND_METHODS = ("original", "hamed_rao", "yue_wang", "pre_whitening", "tfpw")
DEFAULT_RETURN_PERIODS = (2, 5, 10, 25, 50, 100)
DEFAULT_PERCENTILES = (5, 10, 25, 50, 75, 90, 95, 99)

DISCHARGE_VARIABLE = "discharge"


class AnalysisError(Exception):
    """Raised when an analysis cannot be run on the requested series."""


class AnalysisUnavailableError(AnalysisError):
    """Raised when ``aquascope.api`` cannot be imported."""


def analysis_available():
    """Return True when the public AquaScope analysis facade can be imported."""
    try:
        import aquascope.api  # noqa: F401
    except ImportError:
        return False
    return True


def explorer_station_url(source="", station_id=""):
    """Return the Explorer URL for a station, or the Explorer home page."""
    source = str(source or "").strip()
    station_id = str(station_id or "").strip()
    if source and station_id:
        return EXPLORER_URL + "#s=" + quote(source, safe="") + "/" + quote(station_id, safe="")
    return EXPLORER_URL


def unavailable_message(source="", station_id=""):
    """Explain that analysis is optional and point at the Explorer."""
    url = explorer_station_url(source, station_id)
    return (
        "AquaScope analysis needs the aquascope package in this QGIS Python "
        "environment. Catalog search still works without it. "
        f"Open the same analysis in AquaScope Explorer: {url}"
    )


def parse_number_list(value, *, item_type=float, name="values"):
    """Parse a comma-separated list of numbers."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [part.strip() for part in str(value).split(",") if part.strip()]

    parsed = []
    for item in items:
        try:
            parsed.append(item_type(item))
        except (TypeError, ValueError) as exc:
            raise AnalysisError(f"Could not read {name} from {item!r}.") from exc
    return parsed


def observation_url(source, station_id, variable, base_url=BASE_URL):
    """Build the HTTPS URL for one station's daily observation archive."""
    source = str(source or "").strip()
    station_id = str(station_id or "").strip()
    variable = str(variable or "").strip()

    if not source:
        raise AnalysisError("A source is required.")
    if not station_id or station_id in {".", ".."}:
        raise AnalysisError("A valid station ID is required.")
    if not variable:
        raise AnalysisError("A variable is required.")

    station_id = station_id.replace("/", "_")
    if "\\" in station_id:
        raise AnalysisError("Station ID must not contain backslashes.")

    base_url = str(base_url or "").strip()
    parsed = urlsplit(base_url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise AnalysisError("Archive base URL must be a valid HTTPS URL.")

    return (
        base_url.rstrip("/")
        + "/obs/"
        + quote(variable, safe="")
        + "/"
        + quote(source, safe="")
        + "/"
        + quote(station_id, safe="")
        + ".csv.gz"
    )


def parse_observations(raw_bytes, *, compressed=True):
    """Parse archive CSV or CSV.GZ bytes into daily records."""
    if compressed:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as archive:
                csv_bytes = archive.read(MAX_DOWNLOAD_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise AnalysisError("Invalid or unreadable gzip archive.") from exc
        if len(csv_bytes) > MAX_DOWNLOAD_BYTES:
            raise AnalysisError("Decompressed observation data exceeds the size limit.")
    else:
        csv_bytes = raw_bytes

    try:
        csv_data = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AnalysisError("Observation CSV is not valid UTF-8.") from exc

    try:
        reader = csv.DictReader(io.StringIO(csv_data))
        if not reader.fieldnames:
            raise AnalysisError("Observation CSV is empty.")

        fieldnames = [name.strip() if name else name for name in reader.fieldnames]
        reader.fieldnames = fieldnames
        if not {"date", "value"}.issubset(set(fieldnames)):
            raise AnalysisError("Observation CSV must contain date and value columns.")

        records = []
        for row in reader:
            raw_date = (row.get("date") or "").strip()
            raw_value = (row.get("value") or "").strip()
            if not raw_date or not raw_value:
                continue
            try:
                observation_date = date.fromisoformat(raw_date[:10])
                observation_value = float(raw_value)
            except ValueError:
                continue
            if not math.isfinite(observation_value):
                continue
            records.append({"date": observation_date, "value": observation_value})
        return records
    except csv.Error as exc:
        raise AnalysisError("Could not parse observation CSV.") from exc


def fetch_observations(source, station_id, variable, base_url=BASE_URL, timeout=TIMEOUT_SECONDS):
    """Fetch and parse daily observations for one station."""
    url = observation_url(source, station_id, variable, base_url)
    try:
        with urlopen(url, timeout=timeout) as response:
            compressed_data = response.read(MAX_DOWNLOAD_BYTES + 1)
    except HTTPError as exc:
        if exc.code == 404:
            raise AnalysisError("No daily records for this gauge yet.") from exc
        raise AnalysisError(f"Archive server returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise AnalysisError("Could not connect to the observation archive.") from exc

    if len(compressed_data) > MAX_DOWNLOAD_BYTES:
        raise AnalysisError("Observation archive exceeds the download limit.")
    return parse_observations(compressed_data, compressed=True)


def load_series_from_file(path):
    """Read a local CSV or CSV.GZ with date and value columns."""
    path = str(path or "").strip()
    if not path:
        raise AnalysisError("A local observation file path is required.")

    try:
        with open(path, "rb") as handle:
            raw_bytes = handle.read(MAX_DOWNLOAD_BYTES + 1)
    except OSError as exc:
        raise AnalysisError(f"Could not read observation file: {path}") from exc

    if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
        raise AnalysisError("Observation file exceeds the size limit.")

    compressed = path.lower().endswith(".gz")
    return parse_observations(raw_bytes, compressed=compressed)


def records_to_series(records):
    """Convert daily records to a dated pandas Series."""
    import pandas as pd

    if not records:
        raise AnalysisError("The observation series is empty.")

    index = pd.to_datetime([record["date"] for record in records])
    series = pd.Series([record["value"] for record in records], index=index, dtype=float)
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    finite = series[series.map(math.isfinite)]
    if finite.empty:
        raise AnalysisError("The observation series has no usable values.")
    return finite


def load_analysis_series(
    *,
    source="",
    station_id="",
    variable=DISCHARGE_VARIABLE,
    input_file="",
    fetch=fetch_observations,
):
    """Load a daily series from a local file or the public archive."""
    input_file = str(input_file or "").strip()
    if input_file:
        records = load_series_from_file(input_file)
    else:
        records = fetch(source, station_id, variable)
    return records_to_series(records)


def _require_analysis():
    if not analysis_available():
        raise AnalysisUnavailableError(unavailable_message())
    import aquascope.api as api

    return api


def _require_discharge(variable, analysis_name):
    variable = str(variable or DISCHARGE_VARIABLE).strip() or DISCHARGE_VARIABLE
    if variable != DISCHARGE_VARIABLE:
        raise AnalysisError(f"{analysis_name} needs a discharge series, not {variable}.")
    return variable


def _svg_polyline(points, width, height, pad=36):
    if not points:
        return ""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        max_x = min_x + 1
    if min_y == max_y:
        max_y = min_y + 1

    def scale(point):
        x = pad + (point[0] - min_x) / (max_x - min_x) * (width - 2 * pad)
        y = height - pad - (point[1] - min_y) / (max_y - min_y) * (height - 2 * pad)
        return f"{x:.1f},{y:.1f}"

    return " ".join(scale(point) for point in points)


def write_svg_plot(path, title, points, *, x_label="", y_label=""):
    """Write a simple SVG line plot. Returns the path written."""
    path = str(path or "").strip()
    if not path:
        return ""

    width, height = 720, 360
    polyline = _svg_polyline(points, width, height)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="16" y="24" font-size="16" font-family="sans-serif">{_escape_xml(title)}</text>'
        f'<polyline fill="none" stroke="#1976d2" stroke-width="2" points="{polyline}"/>'
        f'<text x="{width / 2:.0f}" y="{height - 8}" text-anchor="middle" font-size="12" '
        f'font-family="sans-serif">{_escape_xml(x_label)}</text>'
        f'<text x="14" y="{height / 2:.0f}" transform="rotate(-90 14 {height / 2:.0f})" '
        f'text-anchor="middle" font-size="12" font-family="sans-serif">{_escape_xml(y_label)}</text>'
        f"</svg>"
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)
    return path


def _escape_xml(value):
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def run_flood_frequency(
    series,
    *,
    method="gev",
    return_periods=None,
    year_start_month=10,
    source="",
    station_id="",
    variable=DISCHARGE_VARIABLE,
):
    """Run flood-frequency analysis and return table rows plus plot points."""
    api = _require_analysis()
    variable = _require_discharge(variable, "Flood frequency analysis")
    method = str(method or "gev").strip()
    if method not in FLOOD_METHODS:
        raise AnalysisError(f"Unknown flood-frequency method {method!r}. Choose from {list(FLOOD_METHODS)}.")

    periods = parse_number_list(return_periods, item_type=int, name="return periods")
    if not periods:
        periods = list(DEFAULT_RETURN_PERIODS)

    try:
        year_start_month = int(year_start_month)
    except (TypeError, ValueError) as exc:
        raise AnalysisError("Year start month must be an integer from 1 to 12.") from exc
    if year_start_month < 1 or year_start_month > 12:
        raise AnalysisError("Year start month must be an integer from 1 to 12.")

    try:
        result = api.flood_analysis(
            series,
            method=method,
            return_periods=periods,
            year_start_month=year_start_month,
        )
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc

    n_years = 0 if result.annual_max is None else int(len(result.annual_max))
    rows = []
    plot_points = []
    for period in periods:
        discharge = result.return_periods.get(period)
        interval = result.confidence_intervals.get(period, (None, None))
        rows.append(
            {
                "source": source,
                "station_id": station_id,
                "variable": variable,
                "method": method,
                "distribution": result.distribution,
                "n_years": n_years,
                "return_period": int(period),
                "discharge": None if discharge is None else float(discharge),
                "ci_low": None if interval[0] is None else float(interval[0]),
                "ci_high": None if interval[1] is None else float(interval[1]),
            }
        )
        if discharge is not None:
            plot_points.append((float(period), float(discharge)))

    return {
        "rows": rows,
        "plot_points": plot_points,
        "plot_title": f"Flood frequency ({method})",
        "x_label": "Return period (years)",
        "y_label": "Discharge (m3/s)",
        "summary": f"Fitted {result.distribution or method} on {n_years} annual maxima.",
    }


def run_flow_duration(
    series,
    *,
    percentiles=None,
    source="",
    station_id="",
    variable=DISCHARGE_VARIABLE,
):
    """Run flow-duration analysis and return the curve table plus plot points."""
    api = _require_analysis()
    variable = _require_discharge(variable, "Flow duration analysis")
    parsed = parse_number_list(percentiles, item_type=float, name="percentiles")
    kwargs = {"percentiles": parsed} if parsed else {}

    try:
        result = api.flow_duration(series, **kwargs)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc

    rows = []
    plot_points = []
    for exceedance, discharge in zip(result.exceedance, result.discharge, strict=True):
        rows.append(
            {
                "source": source,
                "station_id": station_id,
                "variable": variable,
                "exceedance": float(exceedance),
                "discharge": float(discharge),
            }
        )
        plot_points.append((float(exceedance), float(discharge)))

    percentile_note = ", ".join(
        f"Q{int(p) if float(p).is_integer() else p}={value:.4g}" for p, value in result.percentiles.items()
    )
    return {
        "rows": rows,
        "plot_points": plot_points,
        "plot_title": "Flow duration curve",
        "x_label": "Exceedance (%)",
        "y_label": "Discharge (m3/s)",
        "summary": f"Flow duration curve from {len(rows)} values. {percentile_note}".strip(),
        "percentiles": dict(result.percentiles),
    }


def run_trend_analysis(
    series,
    *,
    method="original",
    alpha=0.05,
    source="",
    station_id="",
    variable=DISCHARGE_VARIABLE,
):
    """Run Mann-Kendall trend analysis and return a one-row summary."""
    api = _require_analysis()
    method = str(method or "original").strip()
    if method not in TREND_METHODS:
        raise AnalysisError(f"Unknown trend method {method!r}. Choose from {list(TREND_METHODS)}.")

    try:
        alpha = float(alpha)
    except (TypeError, ValueError) as exc:
        raise AnalysisError("Significance level must be a number between 0 and 1.") from exc
    if not 0 < alpha < 1:
        raise AnalysisError("Significance level must be a number between 0 and 1.")

    try:
        result = api.trend_analysis(series, alpha=alpha, method=method)
    except ImportError as exc:
        raise AnalysisError(f"Trend method {method!r} needs pymannkendall in this QGIS Python environment.") from exc
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc

    start = series.index.min()
    end = series.index.max()
    if isinstance(start, datetime):
        start = start.date()
    if isinstance(end, datetime):
        end = end.date()

    row = {
        "source": source,
        "station_id": station_id,
        "variable": variable,
        "method": result.method,
        "trend": result.trend,
        "significant": bool(result.h),
        "p_value": float(result.p_value),
        "slope": float(result.slope),
        "tau": float(result.tau),
        "z_stat": float(result.z_stat),
        "alpha": float(result.alpha),
        "n_samples": int(result.n_samples),
        "start": str(start),
        "end": str(end),
    }
    plot_points = []
    for timestamp, value in series.items():
        if hasattr(timestamp, "toordinal"):
            x_value = float(timestamp.toordinal())
        else:
            x_value = float(getattr(timestamp, "to_pydatetime")().toordinal())
        plot_points.append((x_value, float(value)))

    significance = "significant" if result.h else "not significant"
    return {
        "rows": [row],
        "plot_points": plot_points,
        "plot_title": f"Trend ({result.trend})",
        "x_label": "Date",
        "y_label": variable.replace("_", " "),
        "summary": (
            f"{result.trend} trend, {significance} at alpha={result.alpha:g}; Sen's slope {result.slope:.6g} per day."
        ),
    }
