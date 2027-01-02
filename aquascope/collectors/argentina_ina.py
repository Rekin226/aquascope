"""Collector for river stage and daily mean discharge from Argentina's INA a5 API (https://alerta.ina.gob.ar/a5).

No reuse terms found for this API (see issue #929).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.water_data import DataSource, GeoLocation, StreamflowReading, WaterLevelReading
from aquascope.utils.http_client import CachedHTTPClient

BASE_URL = "https://alerta.ina.gob.ar/a5/obs/puntual"
STAGE_VAR_ID = 2  # Altura hidrométrica
DAILY_DISCHARGE_VAR_ID = 40  # Caudal medio diario
MEASURED_ID = 1  # medición directa (4 is simulated)


class ArgentinaINACollector(BaseCollector):
    """Collect observed stage and discharge for one INA station."""

    name = "argentina_ina"

    def __init__(self, client: CachedHTTPClient | None = None):
        super().__init__(client or CachedHTTPClient(base_url=BASE_URL))

    def fetch_raw(
        self, station_id: str | None = None, start: str | None = None, end: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        if not (station_id and start and end):
            raise ValueError("station_id, start and end are required.")
        raw: dict[str, Any] = {"station": None, "observations": [], "discharge": []}
        try:
            listing = self.client.get_json("/series", params={"estacion_id": station_id})
            for key, var_id in (("observations", STAGE_VAR_ID), ("discharge", DAILY_DISCHARGE_VAR_ID)):
                for series in listing["rows"]:
                    if series["var"]["id"] == var_id and series["procedimiento"]["id"] == MEASURED_ID:
                        raw["station"] = series["estacion"]
                        raw[key] = self.client.get_json(
                            "/observaciones", params={"series_id": series["id"], "timestart": start, "timeend": end}
                        )
                        break
        except Exception as exc:
            raise CollectorError(f"INA request failed: {exc}", source=self.name, url=BASE_URL, cause=exc) from exc
        return raw

    def normalise(self, raw: dict[str, Any]) -> Sequence[WaterLevelReading | StreamflowReading]:
        station = raw["station"]
        if not station or station.get("public") is False:
            return []
        lon, lat = station["geom"]["coordinates"]
        common = {
            "source": DataSource.ARGENTINA_INA,
            "station_id": str(station["id"]),
            "station_name": station.get("nombre"),
            "location": GeoLocation(latitude=lat, longitude=lon),
        }

        def readings(model: type, field: str, rows: list[dict[str, Any]], **extra: str) -> list:
            return [
                model(
                    **common,
                    reading_datetime=datetime.fromisoformat(row["timestart"].replace("Z", "+00:00")),
                    **extra,
                    **{field: float(row["valor"])},
                )
                for row in rows
                if row.get("valor") is not None
            ]

        return [
            *readings(WaterLevelReading, "water_level", raw["observations"], unit="m"),
            *readings(StreamflowReading, "discharge_cms", raw.get("discharge", []), source_type="in_situ"),
        ]
