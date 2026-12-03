"""Keyless SWOT water levels and lake area from NASA PO.DAAC Hydrocron (#788).

Source: NASA/CNES SWOT. Contract: https://podaac.github.io/hydrocron/timeseries/
Quality flags are preserved, not interpreted; water level is not discharge.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from aquascope.utils.http_client import CachedHTTPClient

ENDPOINT = "https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries"
_FEATURES = {
    "Reach": ("reach_id", 11, "reach_q", "SWOT_L2_HR_RiverSP_D"),
    "PriorLake": ("lake_id", 10, "quality_f", "SWOT_L2_HR_LakeSP_D"),
}


def _utc_time(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value):
        raise ValueError("Hydrocron times must be UTC timestamps (YYYY-MM-DDTHH:mm:ssZ)")
    datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number != -999999999999 else None


def _observations(payload: Any, feature: str, feature_id: str) -> list[dict[str, Any]]:
    results = payload.get("results") if isinstance(payload, dict) else None
    collection = results.get("geojson") if isinstance(results, dict) else None
    if not isinstance(collection, dict) or collection.get("type") != "FeatureCollection":
        raise ValueError("Hydrocron returned an invalid observation response")
    rows = collection.get("features")
    if not isinstance(rows, list):
        raise ValueError("Hydrocron returned invalid observation features")
    id_field, _, quality, _ = _FEATURES[feature]
    observations = []
    for row in rows:
        p = row.get("properties") if isinstance(row, dict) else None
        if not isinstance(p, dict) or str(p.get(id_field)) != feature_id or isinstance(p.get("time_str"), list):
            raise ValueError("Hydrocron returned an unexpected feature or response format")
        try:
            time = _utc_time(p.get("time_str"))
        except (ValueError, TypeError):
            time = None
        lake = feature == "PriorLake"
        observations.append({
            "time": time, "wse": _number(p.get("wse")), "wse_uncertainty": _number(p.get("wse_u")),
            "area_total": _number(p.get("area_total")) if lake else None, "quality_flag": p.get(quality),
            "units": {"wse": p.get("wse_units"), "wse_uncertainty": p.get("wse_u_units"),
                      "area_total": p.get("area_total_units") if lake else None},
        })
    return observations


def swot_observations(
    feature_id: str,
    start_time: str,
    end_time: str,
    *,
    feature: str = "Reach",
    client: CachedHTTPClient | None = None,
) -> dict[str, Any]:
    """Read Version D observations for a SWORD reach or PLD prior lake.

    Args:
        feature_id: An 11-digit SWORD reach or 10-digit PLD lake ID string, not a GEOGLOWS ID.
        start_time: Window start as a UTC timestamp, YYYY-MM-DDTHH:mm:ssZ.
        end_time: Window end, in the same format.
        feature: ``Reach`` or ``PriorLake``.
        client: Optional shared HTTP client; otherwise use a five-minute disk cache.

    Returns:
        Feature, request URL, status and observations with dates, raw quality flags and units.
        Missing measurements are None. ``no_observations`` means this ID/window returned no
        observations; the provider does not distinguish an unknown ID from an empty time window.

    Raises:
        ValueError: Invalid query or unexpected response shape.
        RuntimeError: HTTP or transport failure other than the provider's explicit no-results reply.
    """
    spec = _FEATURES.get(feature)
    if spec is None or not isinstance(feature_id, str) or not re.fullmatch(rf"\d{{{spec[1]}}}", feature_id):
        raise ValueError("Hydrocron requires a Reach (11-digit) or PriorLake (10-digit) ID string")
    start, end = _utc_time(start_time), _utc_time(end_time)
    if start > end:
        raise ValueError("Hydrocron start_time must not be after end_time")
    fields = [spec[0], "time_str", "wse", "wse_u", spec[2]]
    if feature == "PriorLake":
        fields.append("area_total")
    params = {"feature": feature, "feature_id": feature_id, "start_time": start, "end_time": end,
              "collection_name": spec[3], "fields": ",".join(fields), "output": "geojson", "compact": "false"}
    owns_client = client is None
    if client is None:
        client = CachedHTTPClient(cache_dir=Path("data/cache/hydrocron"), cache_ttl_seconds=300, retries=1)
    try:
        try:
            payload = client.get_json(ENDPOINT, params=params, headers={"Accept": "application/json"})
        except RuntimeError as exc:
            cause = exc.__cause__
            if not isinstance(cause, httpx.HTTPStatusError) or cause.response.status_code != 400:
                raise
            try:
                error = cause.response.json().get("error")
            except (ValueError, AttributeError):
                raise exc
            if error != f"400: Results with the specified Feature ID {feature_id} were not found":
                raise
            observations = []
        else:
            observations = _observations(payload, feature, feature_id)
    finally:
        if owns_client:
            client.close()
    return {"feature": feature, "feature_id": feature_id, "url": f"{ENDPOINT}?{urlencode(params)}",
            "status": "ok" if observations else "no_observations", "observations": observations}
