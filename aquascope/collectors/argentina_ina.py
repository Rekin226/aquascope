"""Collector for river stage from Argentina's INA a5 API (https://alerta.ina.gob.ar/a5).

No reuse terms found for this API (see issue #929).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.water_data import DataSource, GeoLocation, WaterLevelReading
from aquascope.utils.http_client import CachedHTTPClient

BASE_URL = "https://alerta.ina.gob.ar/a5/obs/puntual"
STAGE_VAR_ID = 2  # Altura hidrométrica
MEASURED_ID = 1  # medición directa (4 is simulated)


class ArgentinaINACollector(BaseCollector):
    """Collect observed river stage for one INA station."""

    name = "argentina_ina"

    def __init__(self, client: CachedHTTPClient | None = None):
        super().__init__(client or CachedHTTPClient(base_url=BASE_URL))

    def fetch_raw(
        self, station_id: str | None = None, start: str | None = None, end: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if not (station_id and start and end):
            raise ValueError("station_id, start and end are required.")
        try:
            listing = self.client.get_json("/series", params={"estacion_id": station_id})
            series = next(
                (
                    s
                    for s in listing["rows"]
                    if s["var"]["id"] == STAGE_VAR_ID and s["procedimiento"]["id"] == MEASURED_ID
                ),
                None,
            )
            if series is None:
                return {"station": None, "observations": []}
            observations = self.client.get_json(
                "/observaciones", params={"series_id": series["id"], "timestart": start, "timeend": end}
            )
        except Exception as exc:
            raise CollectorError(f"INA request failed: {exc}", source=self.name, url=BASE_URL, cause=exc) from exc
        return {"station": series["estacion"], "observations": observations}

    def normalise(self, raw: dict[str, Any]) -> Sequence[WaterLevelReading]:
        station = raw["station"]
        if not station:
            return []
        lon, lat = station["geom"]["coordinates"]
        return [
            WaterLevelReading(
                source=DataSource.ARGENTINA_INA,
                station_id=str(station["id"]),
                station_name=station.get("nombre"),
                location=GeoLocation(latitude=lat, longitude=lon),
                reading_datetime=datetime.fromisoformat(row["timestart"].replace("Z", "+00:00")),
                water_level=float(row["valor"]),
                unit="m",
            )
            for row in raw["observations"]
            if row.get("valor") is not None
        ]
