"""Daily discharge (parameter 1) from the SMHI hydrological observations API.

Endpoints used (checked on 2026-12-06 with station 2357, Abisko):

- ``parameter/1.json``: the station catalog;
- ``parameter/1/station/{id}/period/corrected-archive/data.csv``: the full daily
  history, ``;``-separated, one ``YYYY-MM-DD;value;quality`` line per day after a
  multi-block header (the archive is not offered as JSON);
- ``parameter/1/station/{id}/period/latest-day/data.json``: the latest daily value.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from aquascope.collectors.base import BaseCollector
from aquascope.schemas.station import Station, in_bbox
from aquascope.utils.http_client import CachedHTTPClient

BASE_URL = "https://opendata-download-hydroobs.smhi.se/api/version/1.0"
PARAMETER = 1  # 1 = daily discharge (m3/s)

#: Station used when none is given: Abisko (Torneälven), daily values since 1984.
#: The dashboard has no station field for plugin sources, so a default matters.
DEFAULT_STATION = "2357"

_CSV_ROW = re.compile(r"^(\d{4}-\d{2}-\d{2});([^;]*);([^;]*)")


class SMHIDischargeReading(BaseModel):
    """One daily discharge value.

    A plugin defines its own record model: AquaScope's ``StreamflowReading`` takes a
    ``source`` from the closed ``DataSource`` enum, which a plugin cannot extend.
    """

    source: str = "smhi_example"
    station_id: str
    station_name: str | None = None
    reading_datetime: datetime
    discharge_cms: float
    unit: str = "m3/s"
    quality_raw: str | None = None


class SMHIDischargeCollector(BaseCollector):
    """Daily discharge at one Swedish station.

    ``build_collector("smhi_example").collect()`` returns the last year at Abisko;
    ``collect(station_id="2357", last_days=None)`` returns the whole history.
    """

    name = "smhi_example"

    def __init__(self, **kwargs):
        # build_collector() may pass options such as api_key; SMHI needs none.
        # A one-hour cache avoids downloading the same archive again and again.
        super().__init__(client=CachedHTTPClient(base_url=BASE_URL, cache_ttl_seconds=3600))

    def fetch_raw(
        self,
        *,
        station_id: str | None = None,
        period: str = "corrected-archive",
        last_days: int | None = 365,
        **kwargs,
    ) -> dict:
        station_id = str(station_id or DEFAULT_STATION)
        base = f"parameter/{PARAMETER}/station/{station_id}/period/{period}"
        if period == "corrected-archive":
            raw = {"format": "csv", "text": self.client.get_text(f"{base}/data.csv")}
        else:
            raw = {"format": "json", "data": self.client.get_json(f"{base}/data.json")}
        raw.update(station_id=station_id, last_days=last_days)
        return raw

    def normalise(self, raw: dict) -> list[SMHIDischargeReading]:
        if raw["format"] == "csv":
            rows, name = _parse_csv(raw["text"])
        else:
            data = raw["data"]
            name = (data.get("station") or {}).get("name")
            rows = [
                (datetime.fromtimestamp(r["date"] / 1000, tz=timezone.utc), r.get("value"), r.get("quality"))
                for r in data.get("value") or []
            ]
        rows = [r for r in rows if r[1] not in (None, "")]  # missing values
        if raw.get("last_days") and rows:
            start = max(r[0] for r in rows) - timedelta(days=raw["last_days"])
            rows = [r for r in rows if r[0] > start]
        return [
            SMHIDischargeReading(
                station_id=raw["station_id"],
                station_name=name,
                reading_datetime=when,
                discharge_cms=float(value),
                quality_raw=quality or None,
            )
            for when, value, quality in rows
        ]

    def stations(self, *, bbox=None, variable=None, max_items=None) -> list[Station]:
        if variable not in (None, "discharge"):
            return []
        catalog = self.client.get_json(f"parameter/{PARAMETER}.json")
        found = []
        for st in catalog.get("station") or []:
            key = str(st.get("key") or st.get("id") or "")  # SMHI gives both
            lat, lon = st.get("latitude"), st.get("longitude")
            if not key or lat is None or lon is None or not in_bbox(lat, lon, bbox):
                continue
            found.append(
                Station(
                    source="smhi_example",
                    station_id=key,
                    name=st.get("name"),
                    latitude=lat,
                    longitude=lon,
                    variables=("discharge",),
                    country="SWE",
                    extra={"active": st.get("active")},
                )
            )
            if max_items and len(found) >= max_items:
                break
        return found


def _parse_csv(text: str):
    """Return ``(rows, station_name)`` from SMHI's archive CSV."""
    lines = text.splitlines()
    name = lines[1].split(";")[0] if len(lines) > 1 else None  # second line: "ABISKO;2357;..."
    rows = []
    for line in lines:
        m = _CSV_ROW.match(line)
        if m:
            day = datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            rows.append((day, m.group(2), m.group(3)))
    return rows, name

