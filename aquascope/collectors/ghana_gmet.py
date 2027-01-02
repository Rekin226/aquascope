"""Hourly precipitation from the Ghana Meteorological Agency's WIS2 core SYNOP feed.

No API key required. See https://wis2.meteo.gov.gh/oapi/openapi?f=json
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta, timezone

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.water_data import ClimateReading, DataSource, GeoLocation
from aquascope.utils.http_client import CachedHTTPClient, RateLimiter

logger = logging.getLogger(__name__)

_ITEMS = "https://wis2.meteo.gov.gh/oapi/collections/urn:wmo:md:gh-gmet:core.surface-based-observations.synop/items"
_PRECIPITATION = "total_precipitation_or_total_water_equivalent"
_PAGE_SIZE = 1000
_MAX_PAGES = 5


def _utc(value: str) -> datetime:
    # Python 3.10's fromisoformat does not yet accept the Z suffix.
    if not isinstance(value, str):
        raise ValueError("Missing timestamp")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return stamp.astimezone(timezone.utc)


def _location(geometry: object) -> GeoLocation | None:
    if not isinstance(geometry, dict) or geometry.get("type") != "Point":
        return None
    coords = geometry.get("coordinates")
    if not isinstance(coords, list) or len(coords) < 2:
        return None
    lon, lat = coords[:2]
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) for n in (lon, lat)):
        return None
    if -180 <= lon <= 180 and -90 <= lat <= 90:
        return GeoLocation(latitude=lat, longitude=lon)
    return None


def _reading(feature: object) -> ClimateReading | None:
    if not isinstance(feature, dict):
        return None
    props = feature.get("properties")
    if not isinstance(props, dict) or props.get("name") != _PRECIPITATION or props.get("units") != "kg m-2":
        return None
    station = props.get("wigos_station_identifier")
    if not isinstance(station, str) or not station.strip():
        return None
    value = props.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    try:
        if not math.isfinite(value):
            return None
        interval = props.get("phenomenonTime")
        if not isinstance(interval, str):
            return None
        start, end = map(_utc, interval.split("/"))
        report = _utc(props["reportTime"])
    except (KeyError, ValueError, OverflowError):
        return None
    if end != report or end - start != timedelta(hours=1):
        return None
    # One kg of liquid water per square metre corresponds to one mm of depth.
    return ClimateReading(
        source=DataSource.GHANA_GMET,
        station_id=station.strip(),
        location=_location(feature.get("geometry")),
        sample_datetime=report,
        parameter="rainfall_mm",
        value=value,
        unit="mm",
        remark=f"phenomenonTime={interval}",
    )


class GhanaGMetCollector(BaseCollector):
    """Collect hourly GMet rainfall, dated by the end of each accumulation."""

    name = "ghana_gmet"

    def __init__(self, client: CachedHTTPClient | None = None) -> None:
        super().__init__(
            client
            or CachedHTTPClient(
                rate_limiter=RateLimiter(max_calls=5, period_seconds=60),
                cache_ttl_seconds=3600,
                retries=2,
            )
        )

    def fetch_raw(
        self,
        *,
        station_id: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        **kwargs,
    ) -> list[dict]:
        """Filter by WIGOS ID and inclusive UTC report dates (YYYY-MM-DD).

        Without filters, request the available feed. Narrow the query if it
        would take more than five pages to avoid silently returning a prefix.
        """
        params = {
            "f": "json",
            "name": _PRECIPITATION,
            "limit": _PAGE_SIZE,
            "sortby": "reportTime,wigos_station_identifier",
        }
        if station_id:
            params["wigos_station_identifier"] = station_id.strip()
        if start_date or end_date:
            start = date.fromisoformat(start_date) if start_date else None
            end = date.fromisoformat(end_date) if end_date else None
            if start and end and start > end:
                raise ValueError("start_date must be on or before end_date")
            lower = f"{start}T00:00:00Z" if start else ".."
            upper = f"{end}T23:59:59Z" if end else ".."
            params["datetime"] = f"{lower}/{upper}"

        features: list[dict] = []
        expected = None
        for _ in range(_MAX_PAGES):
            try:
                page = self.client.get_json(_ITEMS, params={**params, "offset": len(features)}, use_cache=True)
            except Exception as exc:
                raise CollectorError("GMet SYNOP request failed", source=self.name, url=_ITEMS, cause=exc) from exc
            if not isinstance(page, dict) or not isinstance(page.get("features"), list):
                raise CollectorError("Invalid GMet feature collection", source=self.name, url=_ITEMS)
            batch = page["features"]
            total = page.get("numberMatched")
            if total is not None and (isinstance(total, bool) or not isinstance(total, int) or total < 0):
                raise CollectorError("Invalid GMet numberMatched", source=self.name, url=_ITEMS)
            if len(batch) > _PAGE_SIZE or page.get("numberReturned", len(batch)) != len(batch):
                raise CollectorError("Inconsistent GMet page size", source=self.name, url=_ITEMS)
            if features and expected != total:
                raise CollectorError("GMet result size changed while paging", source=self.name, url=_ITEMS)
            expected = total
            features.extend(batch)
            if total is None:
                if len(batch) < _PAGE_SIZE:
                    return features
            elif len(features) == total:
                return features
            elif not batch or len(features) > total:
                raise CollectorError("Inconsistent GMet page count", source=self.name, url=_ITEMS)
            elif total > _MAX_PAGES * _PAGE_SIZE:
                break
        raise CollectorError(
            "GMet page limit exceeded. Narrow the date range or pick a station.", source=self.name, url=_ITEMS
        )

    def normalise(self, raw: list[dict]) -> list[ClimateReading]:
        """Keep reported zeros. Never fill a gap or count an interval twice."""
        readings: dict[tuple[str, datetime], ClimateReading] = {}
        for feature in raw:
            row = _reading(feature)
            if row is None:
                logger.debug("Skipping invalid or non-hourly GMet precipitation feature")
                continue
            key = (row.station_id, row.sample_datetime)
            if key in readings and readings[key].value != row.value:
                raise CollectorError(f"Conflicting GMet rainfall for {key}", source=self.name, url=_ITEMS)
            readings[key] = row
        return list(readings.values())
