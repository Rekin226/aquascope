"""Five-minute rain-gauge totals from Singapore's National Environment Agency.

The data.gov.sg v2 rainfall API is public. An optional API key goes in
the x-api-key header. The publisher warns of gaps and later corrections.
Keep the agency timestamp (UTC+08:00), including seconds on early records,
and never fill a missing interval with zero.

Dataset and API: https://data.gov.sg/datasets/d_6580738cdd7db79374ed3152159fbd69/view
Singapore Open Data Licence version 1.0: https://data.gov.sg/open-data-licence
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from datetime import date, datetime, timedelta

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.station import Station, in_bbox
from aquascope.schemas.water_data import ClimateReading, DataSource, GeoLocation
from aquascope.utils.http_client import CachedHTTPClient, RateLimiter

BASE_URL = "https://api-open.data.gov.sg/v2/real-time/api"
DATASET = "https://data.gov.sg/datasets/d_6580738cdd7db79374ed3152159fbd69/view"


def _dates(start: str | None, end: str | None) -> Iterator[str | None]:
    """No dates means the latest snapshot. One date means just that local day."""
    if start is None:
        start = end
    if start is None:
        yield None
        return
    first = date.fromisoformat(start)
    last = date.fromisoformat(end) if end is not None else first
    if first > last:
        raise ValueError("start_date must be on or before end_date")
    for offset in range((last - first).days + 1):
        yield (first + timedelta(days=offset)).isoformat()


def _location(site: dict) -> GeoLocation | None:
    """Lack of coordinates rules out a spatial match, not a station observation."""
    loc = site.get("location")
    if not isinstance(loc, dict):
        return None
    try:
        return GeoLocation(latitude=loc["latitude"], longitude=loc["longitude"])
    except (KeyError, ValueError):
        return None


class SingaporeNEACollector(BaseCollector):
    """Collect station rainfall in millimetres from data.gov.sg."""

    name = "singapore_nea"

    def __init__(self, api_key: str | None = None, client: CachedHTTPClient | None = None):
        super().__init__(
            client
            or CachedHTTPClient(
                base_url=BASE_URL,
                rate_limiter=RateLimiter(max_calls=6, period_seconds=10),
                cache_ttl_seconds=300,
            )
        )
        self.api_key = api_key

    def _error(self, message: str, cause: Exception | None = None) -> CollectorError:
        return CollectorError(message, source=self.name, url=f"{BASE_URL}/rainfall", cause=cause)

    def _page(self, params: dict[str, str]) -> dict:
        headers = {"x-api-key": self.api_key} if self.api_key else None
        try:
            response = self.client.get_json("rainfall", params=params, headers=headers)
        except (RuntimeError, ValueError) as exc:
            raise self._error(f"NEA rainfall request failed: {exc}", exc) from exc

        if not isinstance(response, dict) or response.get("code") != 0:
            reason = response.get("errorMsg") if isinstance(response, dict) else None
            raise self._error(f"NEA rainfall API error: {reason or 'invalid response'}")
        data = response.get("data")
        if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ("stations", "readings")):
            raise self._error("NEA rainfall response lacks stations or readings")
        if data.get("readingUnit") != "mm" or not re.search(r"\b5 Minute Total\b", str(data.get("readingType"))):
            raise self._error("Expected NEA five-minute rainfall totals in mm")
        if not all(isinstance(s, dict) and isinstance(s.get("id"), str) for s in data["stations"]):
            raise self._error("Invalid NEA station list")
        for reading in data["readings"]:
            if not isinstance(reading, dict) or not isinstance(reading.get("data"), list):
                raise self._error("Invalid NEA rainfall readings")
            if not all(isinstance(r, dict) and isinstance(r.get("stationId"), str) for r in reading["data"]):
                raise self._error("Invalid NEA station reading")
        return data

    def _pages(self, day: str | None) -> Iterator[dict]:
        params = {"date": day} if day is not None else {}
        seen: set[str] = set()
        while True:
            page = self._page(params)
            yield page
            token = page.get("paginationToken")
            if token is None or token == "":
                return
            if not isinstance(token, str) or token in seen:
                raise self._error("Invalid or repeated NEA paginationToken")
            seen.add(token)
            params = {**params, "paginationToken": token}

    def stations(
        self,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        variable: str | None = None,
        max_items: int | None = None,
    ) -> list[Station]:
        """List gauges in the latest snapshot, which can differ from historical pages."""
        if variable not in (None, "precipitation") or (max_items is not None and max_items <= 0):
            return []
        stations = []
        for site in self._page({})["stations"]:
            loc = _location(site)
            if loc is None or not in_bbox(loc.latitude, loc.longitude, bbox):
                continue
            stations.append(
                Station(
                    source=self.name,
                    station_id=site["id"],
                    name=site.get("name"),
                    latitude=loc.latitude,
                    longitude=loc.longitude,
                    country="SGP",
                    variables=("precipitation",),
                    url=DATASET,
                )
            )
            if len(stations) == max_items:
                break
        return stations

    def fetch_raw(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        station_id: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> list[dict]:
        """Fetch the latest snapshot or inclusive Singapore dates (YYYY-MM-DD).

        Either date alone selects one day. The network endpoint returns all
        stations. Both station_id and (west, south, east, north) filter locally.
        """
        pages = []
        for day in _dates(start_date, end_date):
            for page in self._pages(day):
                # A gauge can be absent on the first page but active earlier in the day.
                if bbox is not None:
                    allowed = {
                        site["id"]
                        for site in page["stations"]
                        if (loc := _location(site)) and in_bbox(loc.latitude, loc.longitude, bbox)
                    }
                    if station_id is not None:
                        allowed.intersection_update({station_id})
                elif station_id is not None:
                    allowed = {station_id}
                else:
                    pages.append(page)
                    continue
                readings = [
                    {**reading, "data": [r for r in reading["data"] if r["stationId"] in allowed]}
                    for reading in page["readings"]
                ]
                pages.append({**page, "readings": readings})
        return pages

    def normalise(self, raw: list[dict]) -> list[ClimateReading]:
        """Return chronological five-minute observations without rounding or gap filling."""
        records = []
        for page in raw:
            gauges = {s["id"]: (s.get("name"), _location(s)) for s in page["stations"]}
            for reading in page["readings"]:
                try:
                    timestamp = datetime.fromisoformat(reading.get("timestamp"))
                    if timestamp.tzinfo is None:
                        raise ValueError("missing UTC offset")
                except (TypeError, ValueError) as exc:
                    raise self._error("Invalid NEA rainfall timestamp", exc) from exc
                for item in reading["data"]:
                    value = item.get("value")
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        continue
                    if not math.isfinite(value) or value < 0:
                        continue
                    sid = item["stationId"]
                    name, location = gauges.get(sid, (None, None))
                    records.append(
                        ClimateReading(
                            source=DataSource.SINGAPORE_NEA,
                            station_id=sid,
                            station_name=name,
                            location=location,
                            sample_datetime=timestamp,
                            parameter="rainfall_mm",
                            value=value,
                            unit="mm",
                            remark=page["readingType"],
                        )
                    )
        return sorted(records, key=lambda r: r.sample_datetime)
