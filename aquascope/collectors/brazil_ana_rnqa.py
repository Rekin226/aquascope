"""
Collector for Brazil — ANA RNQA water quality (annual summaries).

ANA's national water-quality programme, the RNQA (Rede Nacional de
Monitoramento da Qualidade das Águas), has no sample-level public API. What
*is* public, with no key or registration, is the ArcGIS FeatureServer behind
the new portal (https://qualidadedaagua.ana.gov.br/), on the SNIRH
infrastructure:

    https://www.snirh.gov.br/arcgis/rest/services/SPR/Indicadores_Qualidade_v31072023/FeatureServer

It publishes one layer per parameter ("série histórica"), one row per
station, in a **wide** layout: ``MED_YYYY`` / ``MIN_YYYY`` / ``MAX_YYYY``
columns hold the annual mean, minimum and maximum for each year. Key fields:
``CDESTACAO`` (station code), ``SGUF`` (state), ``ENTIDADE`` (monitoring
agency), ``CORPODAGUA`` (water body), ``AMBIENTE``, ``LATITUDE`` and
``LONGITUDE`` (WGS84).

Because these are annual aggregates, not measurements taken at an instant,
records are emitted as :class:`~aquascope.schemas.water_data.WaterQualityAnnualSummary`
(one row per station, parameter and year), never as ``WaterQualitySample``, so
the WHO screen and the WQI indices never read a yearly mean as one reading.

Caveats:

- The endpoint is undocumented; ANA has not confirmed it is supported or
  stable (asked via hidro@ana.gov.br, see aquascope issue #346).
- ``maxRecordCount`` is 1000, so every layer is paged with ``resultOffset``.
- Some station codes arrive combined, e.g. ``88027000 ou GER69``. The first
  code becomes ``station_id`` and the rest go in ``alt_ids``.
- Coverage is 1978–2021 (E. coli 1978–2020).
- Sample-level RNQA results are a separate route, through the credentialed
  HidroWebService used by :class:`~aquascope.collectors.brazil_ana.BrazilANACollector`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Sequence

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.schemas.water_data import DataSource, GeoLocation, WaterQualityAnnualSummary
from aquascope.utils.http_client import CachedHTTPClient

logger = logging.getLogger(__name__)

FEATURE_SERVER = "https://www.snirh.gov.br/arcgis/rest/services/SPR/Indicadores_Qualidade_v31072023/FeatureServer"
# The server caps pages at 1000 rows, but these rows are wide (a column per year and
# statistic) and a full page can take longer than the HTTP client's default 30 s, so ask
# for smaller pages and allow a longer read.
PAGE_SIZE = 100
REQUEST_TIMEOUT = 120.0

# parameter -> (layer id, unit). IQA is an index, so it has no unit.
# NOTE: the units are ANA's conventional ones for these parameters and have not
# been read from the layer metadata; confirm against /FeatureServer/<id>?f=pjson.
LAYERS: dict[str, tuple[int, str | None]] = {
    "DO": (2, "mg/L"),
    "total phosphorus": (5, "mg/L"),
    "turbidity": (8, "NTU"),
    "E. coli": (11, "NMP/100 mL"),
    "BOD5": (14, "mg/L"),
    "IQA": (17, None),
}

_YEAR_COLUMN = re.compile(r"^(MED|MIN|MAX)_(\d{4})$", re.IGNORECASE)
_STAT_FIELD = {"MED": "mean", "MIN": "min", "MAX": "max"}
_ID_SEPARATOR = re.compile(r"\s+ou\s+", re.IGNORECASE)


def _clean_float(value: object) -> float | None:
    """Return a finite float, or ``None`` for null/blank/non-numeric values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip().replace(",", "."))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _split_station_codes(raw: object) -> tuple[str, list[str]] | None:
    """Split ``'88027000 ou GER69'`` into ``('88027000', ['GER69'])``; ``None`` when empty."""
    if raw is None:
        return None
    codes = [c.strip() for c in _ID_SEPARATOR.split(str(raw)) if c.strip()]
    if not codes:
        return None
    return codes[0], codes[1:]


class BrazilANARNQACollector(BaseCollector):
    """ANA RNQA water-quality annual summaries from the public SNIRH FeatureServer."""

    name = "brazil_ana_rnqa"

    def __init__(self, client: CachedHTTPClient | None = None, *, page_size: int = PAGE_SIZE):
        super().__init__(client or CachedHTTPClient(timeout=REQUEST_TIMEOUT))
        self.page_size = max(1, min(int(page_size), 1000))

    def fetch_raw(
        self,
        *,
        parameters: Iterable[str] | None = None,
        station_ids: Iterable[str] | None = None,
        max_items: int | None = None,
        **kwargs,
    ) -> list[dict]:
        """Page every requested layer and return ``[{"parameter": ..., "attributes": {...}}, ...]``.

        ``parameters`` selects from :data:`LAYERS` (default: all six).
        ``station_ids`` filters server-side on ``CDESTACAO``. ``max_items``
        caps the rows taken per layer.
        """
        wanted = list(parameters) if parameters is not None else list(LAYERS)
        unknown = [p for p in wanted if p not in LAYERS]
        if unknown:
            raise ValueError(f"Unknown RNQA parameter(s) {unknown}; choose from {list(LAYERS)}")

        where = "1=1"
        if station_ids:
            codes = ",".join("'" + str(s).replace("'", "''") + "'" for s in station_ids)
            where = f"CDESTACAO IN ({codes})"

        rows: list[dict] = []
        for parameter in wanted:
            layer_id, _unit = LAYERS[parameter]
            url = f"{FEATURE_SERVER}/{layer_id}/query"
            taken = 0
            offset = 0
            while True:
                # Ask only for what is still needed: the rows are wide (a column per year and statistic).
                want = self.page_size if max_items is None else min(self.page_size, max_items - taken)
                page = self.client.get_json(
                    url,
                    params={
                        "where": where,
                        "outFields": "*",
                        "f": "json",
                        "returnGeometry": "false",
                        "resultOffset": offset,
                        "resultRecordCount": want,
                    },
                )
                if isinstance(page, dict) and page.get("error"):
                    # ArcGIS reports failures (e.g. "Service not found") inside a 200 body.
                    raise CollectorError(
                        f"ANA RNQA layer {layer_id} ({parameter}) returned an error: {page['error']}",
                        source=self.name,
                        url=url,
                    )
                features = page.get("features", []) if isinstance(page, dict) else []
                if not features:
                    break
                for feat in features:
                    rows.append({"parameter": parameter, "attributes": feat.get("attributes", {})})
                    taken += 1
                    if max_items is not None and taken >= max_items:
                        break
                if max_items is not None and taken >= max_items:
                    break
                if len(features) < want:
                    break
                offset += len(features)
        return rows

    def normalise(self, raw: list[dict]) -> Sequence[WaterQualityAnnualSummary]:
        """Unpivot the wide ``MED_/MIN_/MAX_YYYY`` columns into one summary per station, parameter and year."""
        records: list[WaterQualityAnnualSummary] = []
        for item in raw:
            parameter = item.get("parameter")
            attrs = item.get("attributes") or {}
            if parameter not in LAYERS:
                continue
            codes = _split_station_codes(attrs.get("CDESTACAO"))
            if codes is None:
                continue
            station_id, alt_ids = codes
            unit = LAYERS[parameter][1]

            lat, lon = _clean_float(attrs.get("LATITUDE")), _clean_float(attrs.get("LONGITUDE"))
            location = None
            if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
                location = GeoLocation(latitude=lat, longitude=lon)

            by_year: dict[int, dict[str, float]] = {}
            for column, value in attrs.items():
                match = _YEAR_COLUMN.match(column)
                number = _clean_float(value) if match else None
                if match is None or number is None:
                    continue
                by_year.setdefault(int(match.group(2)), {})[_STAT_FIELD[match.group(1).upper()]] = number

            for year in sorted(by_year):
                records.append(
                    WaterQualityAnnualSummary(
                        source=DataSource.BRAZIL_ANA_RNQA,
                        station_id=station_id,
                        alt_ids=alt_ids,
                        location=location,
                        parameter=parameter,
                        unit=unit,
                        year=year,
                        **by_year[year],
                    )
                )
        return records
