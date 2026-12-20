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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.station import Station, in_bbox
from aquascope.utils.http_client import CachedHTTPClient

BASE_URL = "https://opendata-download-hydroobs.smhi.se/api/version/1.0"
PARAMETER = 1  # 1 = daily discharge (m3/s)

#: Station used when none is given: Abisko (Torneälven), daily values since 1984.
#: The dashboard has no station field for plugin sources, so a default matters.
DEFAULT_STATION = "2357"

_CSV_ROW = re.compile(r"^(\d{4}-\d{2}-\d{2});([^;]*);([^;]*)")

#: One parsed row: (day, raw value, raw quality flag).
Row = tuple[datetime, Any, Any]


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

    ``build_collector("smhi_example").collect()`` returns the 365 days that end on the
    latest observation at Abisko (counted back from that observation, not from today);
    ``collect(station_id="2357", last_days=None)`` returns the whole history.
    """

    name = "smhi_example"

    def __init__(self, client: CachedHTTPClient | None = None, **kwargs):
        # build_collector() may pass options such as api_key; SMHI needs none.
        # A caller (or a test) can pass its own client; otherwise a one-hour cache
        # avoids downloading the same archive again and again.
        super().__init__(client=client or CachedHTTPClient(base_url=BASE_URL, cache_ttl_seconds=3600))

    def fetch_raw(
        self,
        *,
        station_id: str | None = None,
        period: str = "corrected-archive",
        last_days: int | None = 365,
        **kwargs,
    ) -> dict:
        station_id = str(station_id or DEFAULT_STATION)
        fmt = _format_for(period)
        path = f"parameter/{PARAMETER}/station/{station_id}/period/{period}/{fmt.filename}"
        try:
            payload = fmt.download(self.client, path)
        except Exception as exc:
            url = f"{BASE_URL}/{path}"
            raise CollectorError(f"SMHI fetch failed for {url}: {exc}", source=self.name, url=url, cause=exc) from exc
        return {"period": period, "payload": payload, "station_id": station_id, "last_days": last_days}

    def normalise(self, raw: dict) -> list[SMHIDischargeReading]:
        rows, name = _format_for(raw["period"]).parse(raw["payload"])
        rows = [r for r in rows if r[1] not in (None, "")]  # missing values
        rows = _keep_last_days(rows, raw.get("last_days"))
        return [
            SMHIDischargeReading(
                station_id=raw["station_id"],
                station_name=name,
                reading_datetime=when,
                discharge_cms=float(value),
                quality_raw=str(quality) if quality not in (None, "") else None,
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


def _parse_csv(text: str) -> tuple[list[Row], str | None]:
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


def _parse_json(data: dict) -> tuple[list[Row], str | None]:
    """Return ``(rows, station_name)`` from one of SMHI's ``latest-*`` JSON periods."""
    name = (data.get("station") or {}).get("name")
    rows = [
        (datetime.fromtimestamp(r["date"] / 1000, tz=timezone.utc), r.get("value"), r.get("quality"))
        for r in data.get("value") or []
    ]
    return rows, name


def _keep_last_days(rows: list[Row], last_days: int | None) -> list[Row]:
    """Keep the ``last_days`` days that end on the latest row (not on today)."""
    if not last_days or not rows:
        return rows
    start = max(r[0] for r in rows) - timedelta(days=last_days)
    return [r for r in rows if r[0] > start]


@dataclass(frozen=True)
class _Format:
    """How one SMHI response format is downloaded and read."""

    filename: str
    download: Callable[[CachedHTTPClient, str], Any]
    parse: Callable[[Any], tuple[list[Row], str | None]]


_CSV = _Format("data.csv", lambda client, path: client.get_text(path), _parse_csv)
_JSON = _Format("data.json", lambda client, path: client.get_json(path), _parse_json)

#: SMHI serves the corrected archive only as CSV and the ``latest-*`` periods as JSON.
#: A new period or format is one entry here, with no change to the collector.
_PERIOD_FORMATS: dict[str, _Format] = {"corrected-archive": _CSV}


def _format_for(period: str) -> _Format:
    return _PERIOD_FORMATS.get(period, _JSON)
