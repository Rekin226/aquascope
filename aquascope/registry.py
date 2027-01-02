"""Single source of truth for AquaScope's data-source registry.

``SOURCES`` describes every collector once: what it is (label, agency,
country), what it measures (``variables``), how it can be queried
(``supports_bbox``, ``supports_station_lookup``), what it emits
(``output_model``), and on what terms (``license``, ``redistributable``,
``attribution``). It is a plain dict with no collector imports, so it is cheap
to use for CLI ``--source`` choices, dashboard labels, MCP tool descriptions
and the harvest job at import time. The actual collector-class mapping lives
inside :func:`build_collector` and imports ``aquascope.collectors`` lazily.

Two rules keep this honest:

* ``redistributable`` defaults to ``False``. It is only ``True`` when someone
  has read the source's terms and recorded them in ``license``. The archive
  (#188) mirrors observations only from redistributable sources; everything
  else is catalog-only with a link back to the agency.
* ``supports_station_lookup`` must match whether the collector class
  overrides :meth:`aquascope.collectors.base.BaseCollector.stations`. A test
  guards that, together with "every collector class is registered".

Previously duplicated as ``collector_map`` in ``cli.py`` and ``_FACTORIES``
in ``dashboard/views/collect.py`` (issue #58 review, extracted in #163) and
extended with the catalog and license fields in #187.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from aquascope.discovery_plugin_collector import discover_collectors
from aquascope.schemas.station import VARIABLES, Station

logger = logging.getLogger(__name__)

__all__ = [
    "SOURCES",
    "SourceMeta",
    "StationCatalog",
    "build_collector",
    "find_stations",
    "redistributable_sources",
    "source_keys",
    "station_catalogs",
    "station_sources",
]


@dataclass(frozen=True)
class SourceMeta:
    """Everything a consumer needs to know about a source without importing it."""

    key: str
    label: str
    region: str
    description: str
    requires_api_key: bool = False
    api_key_signup_url: str | None = None
    # v2 (#187): provenance, coverage and terms
    agency: str = ""
    country: str = ""  # ISO 3166-1 alpha-3, or "GLOBAL" / "EU"
    homepage: str | None = None
    variables: tuple[str, ...] = ()
    supports_bbox: bool = False
    supports_station_lookup: bool = False
    output_model: str = ""
    license: str = "unknown"
    redistributable: bool = False
    attribution: str = ""
    #: Whether a web page can call the agency's API directly: CORS open to any
    #: origin, and served over https. False when the API whitelists only its
    #: own origin or is plain http; the Explorer then serves the archive mirror
    #: or says plainly that the record is package-only (#408).
    browser_reachable: bool = True

    def __post_init__(self) -> None:
        unknown = [v for v in self.variables if v not in VARIABLES]
        if unknown:
            raise ValueError(f"{self.key}: unknown variable(s) {unknown}; allowed: {list(VARIABLES)}")


def _s(**kwargs) -> SourceMeta:
    return SourceMeta(**kwargs)


SOURCES: dict[str, SourceMeta] = {
    # ── Americas ────────────────────────────────────────────────────────
    "usgs": _s(
        key="usgs", label="USGS Water Data", region="United States",
        description="Daily and instantaneous discharge, gauge height, temperature and water quality from US gauges",
        agency="U.S. Geological Survey", country="USA",
        homepage="https://waterdata.usgs.gov/",
        variables=("discharge", "water_level", "water_quality"),
        supports_bbox=True, supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading | WaterQualitySample",
        license="US-PD", redistributable=True,
        attribution="U.S. Geological Survey, National Water Information System (public domain)",
    ),
    # No reuse terms found for the a5 API (checked 2027-01-01, see #929).
    "argentina_ina": _s(
        key="argentina_ina", label="INA Alerta (a5)", region="Argentina",
        description="River stage and daily mean discharge from Argentina's INA hydrological alert system",
        agency="Instituto Nacional del Agua", country="ARG",
        homepage="https://alerta.ina.gob.ar/",
        variables=("discharge", "water_level"),
        output_model="StreamflowReading | WaterLevelReading",
        license="unknown", redistributable=False,
        attribution="Instituto Nacional del Agua (INA, SIyAH) and the originating station network",
    ),
    "noaa_nwps": _s(
        key="noaa_nwps", label="NOAA NWPS", region="United States",
        description="River stage and discharge observations and forecasts across US stream gauges",
        agency="NOAA National Water Prediction Service", country="USA",
        homepage="https://water.noaa.gov/",
        variables=("discharge", "water_level"),
        supports_bbox=True,
        output_model="StreamflowReading",
        license="US-PD", redistributable=True,
        attribution="NOAA National Water Prediction Service (public domain)",
    ),
    # WQP aggregates USGS NWIS and EPA WQX records and asks for no verbatim
    # attribution: USGS-produced data are public domain and credit is only
    # requested (checked 2026-11-15):
    # https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits
    # EPA geospatial data default to public domain, while non-EPA items stay
    # with their owner, hence the per-organization caveat below:
    # https://www.epa.gov/web-policies-and-procedures/epa-disclaimers
    "wqp": _s(
        key="wqp", label="Water Quality Portal", region="United States",
        description="EPA/USGS harmonised water-quality samples by state",
        agency="EPA / USGS Water Quality Portal", country="USA",
        homepage="https://www.waterqualitydata.us/",
        variables=("water_quality",),
        output_model="WaterQualitySample",
        license="US-PD", redistributable=True,
        attribution="Water Quality Portal (EPA, USGS, NWQMC); check per-organization terms for non-federal data",
    ),
    "camels_cl": _s(
        key="camels_cl", label="CAMELS-CL", region="Chile",
        description="Daily observed streamflow and catchment attributes for 516 Chilean catchments",
        agency="CR2, Universidad de Chile", country="CHL",
        homepage="https://camels.cr2.cl/",
        variables=("discharge",),
        output_model="StreamflowReading",
        license="CC-BY-4.0", redistributable=True,
        attribution="Alvarez-Garreton et al. (2018), CAMELS-CL, CR2",
    ),
    "camels_br": _s(
        key="camels_br", label="CAMELS-BR", region="Brazil",
        description="Daily observed streamflow and catchment attributes for Brazilian catchments",
        agency="CAMELS-BR (Chagas et al.), Zenodo", country="BRA",
        homepage="https://zenodo.org/records/3964745",
        variables=("discharge",),
        output_model="StreamflowReading",
        license="CC-BY-4.0", redistributable=True,
        attribution="Chagas et al. (2020), CAMELS-BR",
    ),
    "canada_hydat": _s(
        key="canada_hydat", label="Canada HYDAT", region="Canada",
        description="Daily mean river discharge from the HYDAT archive (Water Survey of Canada)",
        agency="Environment and Climate Change Canada", country="CAN",
        homepage="https://api.weather.gc.ca/collections/hydrometric-daily-mean",
        variables=("discharge",),
        output_model="StreamflowReading",
        license="Open Government Licence - Canada", redistributable=True,
        attribution=(
            "Contains information licensed under the Open Government Licence - Canada. "
            "Source: Environment and Climate Change Canada, Water Survey of Canada (HYDAT)."
        ),
    ),
    # ── Africa ──────────────────────────────────────────────────────────
    # gh-gmet core SYNOP only. See the WIS2 discovery record and WMO policy in docs/data_sources.md.
    "ghana_gmet": _s(
        key="ghana_gmet", label="Ghana GMet hourly precipitation", region="Ghana",
        description="Hourly precipitation totals at fixed land stations from Ghana's WIS2 SYNOP feed",
        agency="Ghana Meteorological Agency", country="GHA",
        homepage="https://wis2.meteo.gov.gh/oapi/collections?f=html",
        variables=("precipitation",), output_model="ClimateReading",
        license="WMO Unified Data Policy (core)", redistributable=True,
        attribution="Ghana Meteorological Agency, WIS2 gh-gmet core SYNOP",
        browser_reachable=False,  # Duplicate Access-Control-Allow-Origin headers (2026-12-31).
    ),
    "south_africa_dws": _s(
        key="south_africa_dws", label="South Africa DWS Verified Hydrology", region="South Africa",
        description="Verified daily river discharge and point water level from South African gauges",
        agency="South African Department of Water and Sanitation", country="ZAF",
        homepage="https://www.dws.gov.za/Hydrology/",
        variables=("discharge", "water_level"),
        output_model="StreamflowReading | WaterLevelReading",
        license="DWS NIWIS terms (academic, research or personal use)", redistributable=False,
        attribution="Department of Water and Sanitation, Republic of South Africa (copyright proprietor)",
    ),
    # Colorado DWR's portal Terms of Service (https://dwr.state.co.us/Portal/TermsOfUse.htm,
    # read 2026-11-15) grant no licence and require applications that use the feed to carry the
    # disclaimer reproduced in ``attribution``. ``license`` stays "unknown" on purpose: with
    # ``redistributable=False`` that keeps the archive bundle filtering this source out
    # (see ``aquascope/archive/zenodo.py::unverified``).
    "colorado_cdss": _s(
        key="colorado_cdss",
        label="Colorado DWR/CDSS",
        region="United States",
        description="Colorado state telemetry-station discharge observations",
        agency="Colorado Division of Water Resources",
        country="USA",
        homepage="https://dwr.state.co.us/Rest/GET/Help",
        variables=("discharge",),
        supports_bbox=False,
        supports_station_lookup=False,
        output_model="StreamflowReading",
        license="unknown",
        redistributable=False,
        # The portal asks applications to reproduce this block verbatim; keep the casing (#473).
        attribution=(
            "Colorado Division of Water Resources (CDSS/HydroBase). "
            "\"The data made available here has been modified for use from its original source, "
            "which is the State of Colorado. THE STATE OF COLORADO MAKES NO REPRESENTATIONS OR "
            "WARRANTY AS TO THE COMPLETENESS, ACCURACY, TIMELINESS, OR CONTENT OF ANY DATA MADE "
            "AVAILABLE THROUGH THIS SITE. THE STATE OF COLORADO EXPRESSLY DISCLAIMS ALL "
            "WARRANTIES, WHETHER EXPRESS OR IMPLIED, INCLUDING ANY IMPLIED WARRANTIES OF "
            "MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. The data is subject to change "
            "as modifications and updates are complete. It is understood that the information "
            "contained in the Web feed is being used at one's own risk.\""
        ),
    ),
    "brazil_ana": _s(
        key="brazil_ana", label="ANA Hidroweb", region="Brazil",
        description="Telemetric streamflow, stage and rainfall from Brazil's national hydrological network",
        agency="Agência Nacional de Águas e Saneamento Básico (ANA)", country="BRA",
        homepage="https://www.snirh.gov.br/hidroweb/",
        variables=("discharge", "water_level", "precipitation"),
        supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading | ClimateReading",
        license="unknown", redistributable=False,
        attribution="Agência Nacional de Águas e Saneamento Básico (ANA), Hidroweb",
    ),
    "brazil_ana_rnqa": _s(
        key="brazil_ana_rnqa", label="ANA RNQA water quality", region="Brazil",
        description="Annual mean/min/max of DO, BOD, turbidity, phosphorus, E. coli and IQA at Brazilian stations",
        agency="Agência Nacional de Águas e Saneamento Básico (ANA)", country="BRA",
        homepage="https://qualidadedaagua.ana.gov.br/",
        variables=("water_quality", "indicator"),
        output_model="WaterQualityAnnualSummary",
        license="unknown", redistributable=False,
        attribution="Agência Nacional de Águas e Saneamento Básico (ANA), RNQA water-quality network",
    ),
    # ── Europe ──────────────────────────────────────────────────────────
    "uk_ea": _s(
        key="uk_ea", label="Environment Agency (England)", region="United Kingdom",
        description="River level, flow, rainfall and groundwater telemetry from the EA Hydrology API (England)",
        agency="Environment Agency", country="GBR",
        homepage="https://environment.data.gov.uk/hydrology/",
        variables=("discharge", "water_level", "precipitation", "groundwater_level"),
        supports_bbox=True, supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading | WaterQualitySample",
        license="OGL-UK-3.0", redistributable=True,
        attribution="© Environment Agency copyright and/or database right 2015. All rights reserved.",
    ),
    "hubeau_hydrometrie": _s(
        key="hubeau_hydrometrie", label="Hub'Eau hydrométrie", region="France",
        description="Water level and discharge from French national gauges (Hub'Eau v2)",
        agency="Eaufrance / SCHAPI (Hub'Eau)", country="FRA",
        homepage="https://hubeau.eaufrance.fr/page/api-hydrometrie",
        variables=("discharge", "water_level"),
        supports_bbox=True, supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading",
        license="etalab-2.0", redistributable=True,
        attribution="Hub'Eau, Eaufrance, Licence Ouverte / Open Licence 2.0",
    ),
    "pegelonline": _s(
        key="pegelonline", label="PEGELONLINE", region="Germany",
        description="Water level and discharge from German federal waterways (WSV), last 31 days",
        agency="Wasserstraßen- und Schifffahrtsverwaltung des Bundes", country="DEU",
        homepage="https://www.pegelonline.wsv.de/",
        variables=("water_level", "discharge"),
        supports_station_lookup=True,
        output_model="WaterLevelReading | StreamflowReading",
        license="DL-DE-ZERO-2.0", redistributable=True,
        attribution="Wasserstraßen- und Schifffahrtsverwaltung des Bundes (WSV), PEGELONLINE (dl-de/zero-2-0)",
    ),
    "ireland_opw": _s(
        key="ireland_opw", label="Ireland OPW", region="Ireland",
        description="River and lake water levels from waterlevel.ie (15-minute)",
        agency="Office of Public Works", country="IRL",
        homepage="https://waterlevel.ie/",
        variables=("water_level",),
        supports_station_lookup=True,
        output_model="WaterLevelReading",
        license="CC-BY-4.0", redistributable=True,
        attribution=(
            "Contains Irish Public Sector Information licensed under a Creative Commons "
            "Attribution 4.0 International (CC BY 4.0) licence (source http://waterlevel.ie "
            "- provided by the Office of Public Works.)"
        ),
    ),
    "greece_hydroscope": _s(
        key="greece_hydroscope", label="Greece Hydroscope", region="Greece",
        description="National hydrological databank: daily river stage (1949-2013), monthly discharge and rainfall",
        agency="Hydroscope consortium (ΥΠΕΝ, ΕΜΥ, ΥΠΑΑΤ)", country="GRC",
        homepage="https://hydroscope.gr/",
        variables=("water_level", "discharge", "precipitation"),
        supports_bbox=True,
        supports_station_lookup=True,
        output_model="WaterLevelReading | StreamflowReading | ClimateReading",
        license="unknown", redistributable=False,
        attribution="Hydroscope, the Greek National Databank for Hydrological and Meteorological Information",
        browser_reachable=False,  # plain http, and CORS only for localhost (#408)
    ),
    # Licence: https://openhi.net/licence/ (page modified 2020-05-13, checked
    # 2026-11-16) says, verbatim: "The OpenHi.net data are provided under the
    # Creative Commons Attribution-ShareAlike International 4.0 licence". The
    # Greek twin (https://openhi.net/licence-el/) says the same. CC BY-SA 4.0
    # section 3(a)(1) asks for a hyperlink to the material, a link to the
    # licence, and an indication that the material was modified; the collector
    # converts units and the Archive folds the 15-minute series to daily values,
    # so the attribution carries all three.
    "greece_openhi": _s(
        key="greece_openhi", label="Greece OpenHi.net", region="Greece",
        description="Live 15-minute discharge, stage, rainfall, climate and water quality from the ITIA/NTUA network",
        agency="ITIA, National Technical University of Athens", country="GRC",
        homepage="https://openhi.net/",
        variables=("discharge", "water_level", "precipitation", "climate", "water_quality", "evapotranspiration"),
        supports_bbox=True,
        supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading | ClimateReading | WaterQualitySample",
        license="CC-BY-SA-4.0", redistributable=True,
        attribution=(
            "OpenHi.net, Open Hydrosystem Information Network (ITIA, NTUA), https://openhi.net/, "
            "licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); "
            "modified by AquaScope (units converted; 15-minute series aggregated to daily in the Archive)"
        ),
        browser_reachable=False,  # CORS only for localhost; the Explorer serves the archive mirror (#408)
    ),
    "poland_imgw": _s(
        key="poland_imgw", label="Poland IMGW-PIB", region="Poland",
        description=(
            "Daily river stage and discharge from 1951 (hydrological-year archive) plus the live "
            "network state with alarm and warning stages"
        ),
        agency="IMGW-PIB, Instytut Meteorologii i Gospodarki Wodnej", country="POL",
        homepage="https://danepubliczne.imgw.pl/",
        variables=("discharge", "water_level", "water_quality"),
        supports_bbox=True,
        supports_station_lookup=True,
        output_model="StreamflowReading | WaterLevelReading | WaterQualitySample",
        license="IMGW-PIB-open-data", redistributable=True,
        attribution=(
            "Źródłem pochodzenia danych jest Instytut Meteorologii i Gospodarki Wodnej – Państwowy Instytut Badawczy; "
            "Dane Instytutu Meteorologii i Gospodarki Wodnej – Państwowego Instytutu Badawczego zostały "
            "przetworzone (source: IMGW-PIB, data processed)"
        ),
        browser_reachable=False,  # the live API allows CORS, the archive zips do not; the Explorer serves the mirror
    ),
    "eu_wfd": _s(
        key="eu_wfd", label="EU Water Framework Directive", region="Europe",
        description="EEA DiscoData ecological and chemical status of European water bodies",
        agency="European Environment Agency", country="EU",
        homepage="https://discodata.eea.europa.eu/",
        variables=("water_quality",),
        output_model="WaterQualitySample",
        # EEA's own terms, read 2026-11-15. The Legal notice
        # (https://www.eea.europa.eu/en/legal-notice, modified 2026-07-02) publishes EEA material under
        # CC BY 4.0 and requires the Agency to be acknowledged as the original source: "provided that the
        # EEA is always acknowledged as the original source of the material ... Such acknowledgment must be
        # included in each copy of the material". The dataset's own record
        # (https://sdi.eea.europa.eu/catalogue/datahub/api/records/77976729-1aeb-4b61-a673-83db6c6a2ab2)
        # says "License CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Copyright holder:
        # European Environment Agency (EEA)" with "No limitations to public access": re-use is free of
        # charge for commercial and non-commercial purposes, so the source stays redistributable.
        license="CC-BY-4.0", redistributable=True,
        attribution=(
            "© European Environment Agency (EEA), Waterbase – Water Quality ICM, 2025 (CC BY 4.0); "
            "compiled by the EEA from the WISE SoE reporting by EEA member and cooperating countries"
        ),
    ),
    # ── Asia ────────────────────────────────────────────────────────────
    "taiwan_wra_level": _s(
        key="taiwan_wra_level", label="Taiwan WRA water level", region="Taiwan",
        description="Real-time river stage snapshot across all WRA stations",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://opendata.wra.gov.tw/",
        variables=("water_level",),
        output_model="WaterLevelReading",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "經濟部水利署 2017 [即時水位資料]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之 (Water Resources Agency, MOEA; "
            "Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_wra_reservoir": _s(
        key="taiwan_wra_reservoir", label="Taiwan WRA reservoirs", region="Taiwan",
        description="Daily reservoir storage and operations",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://opendata.wra.gov.tw/",
        variables=("reservoir_storage",),
        output_model="ReservoirStatus",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "經濟部水利署 2017 [水庫每日營運狀況]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之 (Water Resources Agency, MOEA; "
            "Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_wra_groundwater": _s(
        key="taiwan_wra_groundwater", label="Taiwan WRA groundwater (annual)", region="Taiwan",
        description="Annual groundwater levels for the WRA well network, with well metadata",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://opendata.wra.gov.tw/",
        variables=("groundwater_level",),
        output_model="GroundwaterLevel",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "經濟部水利署 2017 [地下水水位年度統計]；"
            "經濟部水利署 2017 [地下水水位觀測井井況]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之 (Water Resources Agency, MOEA; "
            "Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_wra_groundwater_daily": _s(
        key="taiwan_wra_groundwater_daily", label="Taiwan WRA groundwater (daily)", region="Taiwan",
        description="Daily groundwater levels per zone from the WRA HydroInfo (gweb) portal",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://gweb.wra.gov.tw/",
        variables=("groundwater_level",),
        output_model="GroundwaterLevel",
        license="unknown", redistributable=False,
        attribution="Water Resources Agency, Ministry of Economic Affairs",
    ),
    "taiwan_wra_fhy": _s(
        key="taiwan_wra_fhy", label="Taiwan WRA FHY real-time", region="Taiwan",
        description="Real-time water level, rainfall and discharge (FHY portal)",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://fhy.wra.gov.tw/",
        variables=("water_level", "precipitation", "discharge"),
        output_model="WaterQualitySample",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "經濟部水利署 2017 [防災資訊服務網]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之 (Water Resources Agency, MOEA; "
            "Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_wra_iot": _s(
        key="taiwan_wra_iot", label="Taiwan WRA IoT", region="Taiwan",
        description="Real-time groundwater level (v2 API; rainfall requires paid membership, not supported)",
        agency="Water Resources Agency, MOEA", country="TWN",
        homepage="https://iot.wra.gov.tw/",
        variables=("groundwater_level",),
        output_model="WaterQualitySample",
        # The IoT portal (read 2026-11-16) never names the Open Government Data
        # License: its 政府網站資料開放宣告 (https://iot.wra.gov.tw/information.jsp)
        # grants free, non-exclusive, sub-licensable re-use provided the source is
        # stated. Record that declaration rather than claiming the OGDL.
        license="WRA-Open-Data-Declaration (free re-use with attribution)", redistributable=True,
        attribution=(
            "經濟部水利署水資源物聯網入口網 (Water Resources Agency, MOEA, Water Resources IoT portal), "
            "https://iot.wra.gov.tw/; the portal's 政府網站資料開放宣告 "
            "(https://iot.wra.gov.tw/information.jsp) grants re-use provided the source is stated; "
            "real-time groundwater level only (rainfall needs a paid membership)"
        ),
    ),
    "taiwan_datagov": _s(
        key="taiwan_datagov", label="Taiwan data.gov.tw", region="Taiwan",
        description="Open-government real-time river and groundwater levels",
        agency="data.gov.tw (WRA datasets)", country="TWN",
        homepage="https://data.gov.tw/",
        variables=("water_level", "groundwater_level"),
        output_model="WaterLevelReading",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "經濟部水利署 (Water Resources Agency, MOEA) 2017 [即時水位資料]；"
            "經濟部水利署 2023 [即時地下水水位資料]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之"
            " (Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_civil_iot": _s(
        key="taiwan_civil_iot", label="Taiwan Civil IoT", region="Taiwan",
        description="SensorThings water observations (flood sensors, level, flow, rain)",
        agency="Civil IoT Taiwan", country="TWN",
        homepage="https://ci.taiwan.gov.tw/",
        variables=("water_level", "discharge", "precipitation"),
        output_model="WaterQualitySample",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "國家災害防救科技中心 (NCDR) Civil IoT 水利感測資料；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之"
            " (Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_cwa": _s(
        key="taiwan_cwa", label="Taiwan CWA climate stations", region="Taiwan",
        description="Daily station climate observations (rainfall, temperature, humidity, wind, evaporation) via CODIS",
        agency="Central Weather Administration", country="TWN",
        homepage="https://codis.cwa.gov.tw/",
        variables=("climate", "precipitation"),
        supports_station_lookup=True,
        output_model="ClimateReading",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "交通部中央氣象署 CODiS 氣候觀測資料查詢服務"
            " (政府網站資料開放宣告: https://www.cwa.gov.tw/V8/C/information.html)；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之"
            " (Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "taiwan_moenv": _s(
        key="taiwan_moenv", label="Taiwan MOENV", region="Taiwan",
        description="River water-quality monitoring (requires free MOENV key)",
        requires_api_key=True, api_key_signup_url="https://data.moenv.gov.tw/en/apikey",
        agency="Ministry of Environment", country="TWN",
        homepage="https://data.moenv.gov.tw/",
        variables=("water_quality",),
        output_model="WaterQualitySample",
        license="OGDL-Taiwan-1.0", redistributable=True,
        attribution=(
            "環境部 (Ministry of Environment) 2013 [河川水質監測資料]；"
            "此開放資料依政府資料開放授權條款 (Open Government Data License) 進行公眾釋出，"
            "使用者於遵守本條款各項規定之前提下，得利用之"
            " (Open Government Data License: https://data.gov.tw/license)"
        ),
    ),
    "japan_mlit": _s(
        key="japan_mlit", label="Japan MLIT", region="Japan",
        description=(
            "Not offered: the Water Information Database disallows its data "
            "path for every crawler and asks programmatic users to use the "
            "paid 水防災オープンデータ service instead"
        ),
        agency="Ministry of Land, Infrastructure, Transport and Tourism", country="JPN",
        homepage="https://www1.river.go.jp/",
        variables=("water_level", "discharge", "water_quality", "precipitation"),
        output_model="WaterQualitySample",
        license="Public Data License (Version 1.0)", redistributable=True,
        attribution=(
            "Ministry of Land, Infrastructure, Transport and Tourism "
            "(Public Data License 1.0, https://www1.river.go.jp/)"
        ),
        # robots.txt disallows /water-inf-app/ (Crawl-delay: 3600) and the FAQ
        # points at the paid 水防災オープンデータ service, so neither the
        # package nor a browser reads the site (#168).
        browser_reachable=False,
    ),
    # These HRFCO terms cover its own water-level, discharge and rainfall series.
    # Dam storage and water quality follow their respective owners' terms and must
    # not be added to HARVESTABLE on the strength of this licence alone.
    "korea_wamis": _s(
        key="korea_wamis", label="Korea WAMIS", region="South Korea",
        description="Water level, discharge, quality and dam storage by basin",
        agency="Han River Flood Control Office, Ministry of Climate, Energy and Environment", country="KOR",
        homepage="http://www.wamis.go.kr/",
        variables=("water_level", "discharge", "water_quality", "reservoir_storage"),
        output_model="WaterQualitySample",
        license="HRFCO Open API Terms (free use with attribution)", redistributable=True,
        attribution=(
            "출처: 기후에너지환경부 한강홍수통제소 · 국가수자원관리종합정보시스템(WAMIS), "
            "https://www.wamis.go.kr/ (source: Han River Flood Control Office, Ministry of Climate, "
            "Energy and Environment, WAMIS; free re-use under the HRFCO Open API terms, attribution required)"
        ),
    ),
    "india_wris": _s(
        key="india_wris", label="India WRIS", region="India",
        description="River water level by state / district / agency",
        agency="India-WRIS, Ministry of Jal Shakti", country="IND",
        homepage="https://indiawris.gov.in/",
        variables=("water_level",),
        output_model="WaterLevelReading",
        license="unknown", redistributable=False,
        attribution="India-WRIS, Ministry of Jal Shakti, Government of India",
    ),
    # NEA dataset and API terms checked 2026-12-31 (#927).
    "singapore_nea": _s(
        key="singapore_nea", label="Singapore NEA rainfall", region="Singapore",
        description="Five-minute rain-gauge totals from data.gov.sg",
        agency="National Environment Agency", country="SGP",
        homepage="https://data.gov.sg/datasets/d_6580738cdd7db79374ed3152159fbd69/view",
        variables=("precipitation",), supports_bbox=True, supports_station_lookup=True,
        output_model="ClimateReading",
        license="Singapore Open Data Licence version 1.0", redistributable=True,
        attribution=(
            "Contains information from Rainfall across Singapore, National Environment Agency, "
            "via data.gov.sg under the Singapore Open Data Licence version 1.0 "
            "(https://data.gov.sg/open-data-licence)."
        ),
    ),
    # ── Oceania ─────────────────────────────────────────────────────────
    "bom": _s(
        key="bom", label="BOM Water Data Online", region="Australia",
        description="Streamflow, water level, storage and groundwater level from ~8,000 Australian gauging stations",
        agency="Bureau of Meteorology", country="AUS",
        homepage="http://www.bom.gov.au/waterdata/",
        variables=("discharge", "water_level", "reservoir_storage", "groundwater_level", "precipitation",
                   "water_quality"),
        output_model="StreamflowReading | WaterLevelReading | WaterQualitySample",
        license="CC-BY-3.0-AU", redistributable=True,
        attribution="Bureau of Meteorology, © Commonwealth of Australia",
        supports_station_lookup=True,
        browser_reachable=False,  # KiWIS answers any cross-origin request (an Origin header) with 403
    ),
    # ── Global ──────────────────────────────────────────────────────────
    "grdc": _s(
        key="grdc", label="GRDC river discharge", region="Global",
        description="In-situ gauges (Zenodo subset) and RSEG satellite discharge estimates",
        agency="Global Runoff Data Centre (BfG)", country="GLOBAL",
        homepage="https://grdc.bafg.de/",
        variables=("discharge",),
        output_model="StreamflowReading",
        license="GRDC Policy Guidelines", redistributable=False,
        attribution="The Global Runoff Data Centre, 56068 Koblenz, Germany",
    ),
    "openmeteo": _s(
        key="openmeteo", label="Open-Meteo", region="Global",
        description="Weather history, forecasts and GloFAS river discharge for any coordinate",
        agency="Open-Meteo", country="GLOBAL",
        homepage="https://open-meteo.com/",
        variables=("precipitation", "climate", "discharge"),
        supports_bbox=False,
        output_model="WaterQualitySample",
        license="CC-BY-4.0", redistributable=True,
        attribution="Open-Meteo.com (CC BY 4.0); ERA5 and GloFAS via Copernicus",
    ),
    "copernicus": _s(
        key="copernicus", label="Copernicus EWDS", region="Global",
        description="GloFAS river discharge from the Early Warning Data Store (requires free EWDS key)",
        requires_api_key=True, api_key_signup_url="https://ewds.climate.copernicus.eu/how-to-api",
        agency="ECMWF / Copernicus Emergency Management Service (CEMS)", country="GLOBAL",
        homepage="https://ewds.climate.copernicus.eu/",
        variables=("climate", "discharge"),
        output_model="WaterQualitySample",
        license="CEMS-FLOODS-licence", redistributable=True,
        attribution="Generated using Copernicus Emergency Management Service information (GloFAS, EWDS)",
    ),
    "gemstat": _s(
        key="gemstat", label="GEMStat water quality", region="Global",
        description="UNEP global surface and groundwater quality archive (~200 MB, cached locally)",
        agency="UNEP GEMS/Water", country="GLOBAL",
        homepage="https://gemstat.org/",
        variables=("water_quality",),
        output_model="WaterQualitySample",
        license="CC-BY-4.0", redistributable=True,
        attribution=("Heinle, Lisniak and Saile, UNEP GEMS/Water Global Freshwater Quality Archive "
                     "(https://doi.org/10.5281/zenodo.13881899); "
                     "observations provided by national hydrological services"),
    ),
    "sdg6": _s(
        key="sdg6", label="UN SDG 6 indicators", region="Global",
        description="Country-level water and sanitation indicators (water stress, IWRM, …)",
        agency="UN Statistics Division", country="GLOBAL",
        homepage="https://unstats.un.org/sdgs/",
        variables=("indicator",),
        output_model="SDG6Indicator",
        license="UNdata Terms of Use", redistributable=True,
        attribution="United Nations Statistics Division, SDG Global Database (UNdata)",
    ),
    "aquastat": _s(
        key="aquastat", label="FAO AQUASTAT", region="Global",
        description="National water resources and agricultural water-use statistics",
        agency="FAO", country="GLOBAL",
        homepage="https://data.apps.fao.org/aquastat/",
        variables=("indicator",),
        output_model="AquastatRecord",
        license="CC-BY-4.0", redistributable=True,
        attribution="FAO AQUASTAT (© FAO, CC BY 4.0; https://data.apps.fao.org/aquastat/)",
    ),
    "wapor": _s(
        key="wapor", label="FAO WaPOR", region="Africa & Near East",
        description="Remote-sensing evapotranspiration and biomass productivity rasters",
        agency="FAO WaPOR", country="GLOBAL",
        homepage="https://data.apps.fao.org/wapor/",
        variables=("evapotranspiration",),
        supports_bbox=True,
        output_model="WaPORObservation",
        # FAO's own catalogue record for WaPOR v3 states CC BY-NC-SA 4.0 in the
        # dataset citation and in resourceConstraints (checked 2026-11-15):
        # https://data.apps.fao.org/catalog/iso/ab083169-4ef6-4185-b39c-700ba01dcd52
        license="CC-BY-NC-SA-4.0", redistributable=False,
        attribution="FAO WaPOR database, License: CC BY-NC-SA 4.0",
    ),
}

#: Keys of the sources shipped with Aquascope, frozen before any plugin is added.
BUILTIN_SOURCE_KEYS: frozenset[str] = frozenset(SOURCES)

#: Collector classes provided by installed plugins, keyed by source key (#55).
_PLUGIN_COLLECTORS: dict[str, type] = {}


def register_plugin_sources() -> None:
    """Register metadata and collector classes from installed third-party plugins."""

    discovered = discover_collectors()

    for key, plugin in discovered.items():


        if key in SOURCES:
            logger.warning("Skipping plugin %r: a built-in source already uses this key", key)
            continue

        metadata = plugin.get("metadata")

        # Check that metadata is a dictionary
        if not isinstance(metadata, dict):
            logger.warning("Skipping plugin %r: invalid metadata", key)
            continue

        try:
            metadata = dict(metadata)
            metadata["key"] = key

            SOURCES[key] = _s(**metadata)
            _PLUGIN_COLLECTORS[key] = plugin["collector"]

        except (TypeError, ValueError):
            logger.warning(
                "Skipping plugin %r: invalid source metadata",
                key,
                exc_info=True,
            )


register_plugin_sources()


@dataclass(frozen=True)
class ContextLayerMeta:
    """A place-context dataset (#520): read at a point or over an area, never a gauge record.

    Kept apart from ``SOURCES`` because these are not collectors: there is no station, no schema record and
    no harvest. ``mirrored`` says whether the Archive keeps a copy (only for licences that allow it, see
    ``redistributable``); the rest are read in place over HTTP range requests.
    """

    key: str
    label: str
    provider: str
    description: str
    license: str
    attribution: str
    homepage: str
    citation: str = ""
    redistributable: bool = False
    mirrored: bool = False
    #: Whether the page can read it directly (CORS open to the Explorer's origin, checked 2026-10-08).
    browser_reachable: bool = True
    #: A name short enough for a credits line ("Groundsource", "SoilGrids").
    short: str = ""


CONTEXT_LAYERS: dict[str, ContextLayerMeta] = {
    "groundsource": ContextLayerMeta(
        key="groundsource", short="Groundsource",
        label="Flood events from news (Groundsource)", provider="Google Research",
        description="About 2.6 million flood events extracted from news articles in more than 150 countries, "
                    "with dates and an affected area",
        license="CC-BY-4.0", redistributable=True, mirrored=True,
        attribution="Groundsource: A Dataset of Flood Events from News (Mayo et al. 2026, Google), CC BY 4.0",
        homepage="https://doi.org/10.5281/zenodo.18647054",
        citation="Mayo, R. et al. (2026). Groundsource: A Dataset of Flood Events from News. Zenodo. "
                 "doi:10.5281/zenodo.18647054",
    ),
    "microsoft_floods": ContextLayerMeta(
        key="microsoft_floods", short="Microsoft Sentinel-1 floods",
        label="Floods seen by Sentinel-1 radar, 2014 to 2024",
        provider="Microsoft AI for Good Lab",
        description="Flood detections from ten years of Sentinel-1 radar at 20 m (October 2014 to September 2024), "
                    "with a per-pixel count of the months in which flooding was seen",
        license="MIT", redistributable=True, mirrored=True,
        attribution="Microsoft AI for Good Lab global flood dataset (Sentinel-1, 2014-2024), MIT licence",
        homepage="https://huggingface.co/datasets/ai-for-good-lab/ai4g-flood-dataset",
        citation="Misra, A. et al. (2025). Mapping global floods with 10 years of satellite radar data. "
                 "Nature Communications 16, 5762. doi:10.1038/s41467-025-60973-1",
    ),
    "surface_water": ContextLayerMeta(
        key="surface_water", short="JRC Global Surface Water",
        label="Surface water since 1984 (JRC Global Surface Water)",
        provider="European Commission JRC / Google",
        description="How often each 30 m pixel was water between March 1984 and December 2024, and the "
                    "occurrence change intensity between 1984-1999 and 2000-2024 (a normalised difference, "
                    "Landsat, release v1.5)",
        license="free and open, no restrictions (Copernicus)",
        attribution="Source: EC JRC/Google, Global Surface Water v1.5 (Pekel et al. 2016)",
        homepage="https://global-surface-water.appspot.com/",
        citation="Pekel, J.-F., Cottam, A., Gorelick, N. and Belward, A. S. (2016). High-resolution mapping of "
                 "global surface water and its long-term changes. Nature 540, 418-422. doi:10.1038/nature20584",
    ),
    "flood_hazard": ContextLayerMeta(
        key="flood_hazard", short="JRC GloFAS flood hazard maps",
        label="Modelled flood depth by return period (JRC GloFAS)",
        provider="European Commission JRC (CEMS-GloFAS)",
        description="River flood depth at about 90 m for the 10 to 500-year floods, from the CEMS-GloFAS "
                    "global flood hazard maps v2.1.2, read from a community Cloud-Optimized GeoTIFF mirror. JRC's "
                    "copyright notice licenses the dataset under CC BY 4.0 (credit given, changes indicated); its "
                    "README says no restrictions, a free and open Copernicus product (both read 2026-10-10)",
        license="CC-BY-4.0",
        attribution="European Union, 2016-2021, GloFAS: global river flood hazard maps v2.1.2 (CEMS); COG mirror "
                    "by N. Lebovits on Source Cooperative",
        homepage="https://data.jrc.ec.europa.eu/collection/id-0054",
        citation="JRC CEMS-GloFAS global river flood hazard maps v2.1.2, https://data.jrc.ec.europa.eu/collection/id-0054",
    ),
    "dams": ContextLayerMeta(
        key="dams", short="Global Dam Watch",
        label="Dams and reservoirs (Global Dam Watch)", provider="Global Dam Watch consortium",
        description="41,145 dams and barriers with name, river, year, height, storage capacity and main use",
        license="CC-BY-4.0", redistributable=True, mirrored=True,
        attribution="Global Dam Watch database v1.0 (Lehner et al. 2024), CC BY 4.0",
        homepage="https://doi.org/10.6084/m9.figshare.25988293.v1",
        citation="Lehner, B. et al. (2024). Global Dam Watch database version 1.0. figshare. "
                 "doi:10.6084/m9.figshare.25988293.v1",
    ),
    "soil": ContextLayerMeta(
        key="soil", short="SoilGrids",
        label="Soil texture and water holding (SoilGrids 2.0)", provider="ISRIC - World Soil Information",
        description="Sand, silt and clay of the top 30 cm and the water held between field capacity (33 kPa) and "
                    "wilting point (1500 kPa) in the top metre, from the 1 km SoilGrids aggregates",
        license="CC-BY-4.0",
        attribution="SoilGrids 2.0, ISRIC - World Soil Information (CC BY 4.0)",
        homepage="https://files.isric.org/soilgrids/latest/data_aggregated/",
        citation="Poggio, L. et al. (2021). SoilGrids 2.0: producing soil information for the globe with "
                 "quantified spatial uncertainty. SOIL 7, 217-240. doi:10.5194/soil-7-217-2021",
    ),
    "actual_et": ContextLayerMeta(
        key="actual_et", short="FAO WaPOR",
        label="Actual evapotranspiration (FAO WaPOR v3)", provider="FAO",
        description="Annual actual evapotranspiration and interception (AETI) at 300 m, 2018 onward, from the "
                    "wapor source; FAO's WaPOR catalogue (read 2026-11-15) states CC BY-NC-SA 4.0, so the "
                    "non-commercial and share-alike terms apply to this layer too",
        license="CC-BY-NC-SA-4.0",
        attribution="FAO WaPOR v3, L1 AETI annual (CC BY-NC-SA 4.0)",
        homepage="https://data.apps.fao.org/wapor/",
        citation="FAO (2024). WaPOR v3. https://www.fao.org/in-action/remote-sensing-for-water-productivity/",
    ),
    "rain_gauge": ContextLayerMeta(
        key="rain_gauge", short="NOAA GHCN-Daily",
        label="Nearest rain gauge (NOAA GHCN-Daily)", provider="NOAA NCEI",
        description="The nearest GHCN-Daily station that records precipitation, and a summary of its record",
        license="CC0-1.0", redistributable=True, mirrored=True,
        attribution="NOAA NCEI, Global Historical Climatology Network - Daily (via NOAA Open Data Dissemination, CC0)",
        homepage="https://registry.opendata.aws/noaa-ghcn/",
        citation="Menne, M. J. et al. (2012). An overview of the Global Historical Climatology Network-Daily "
                 "database. J. Atmos. Oceanic Technol. 29, 897-910. doi:10.1175/JTECH-D-11-00103.1",
    ),
    "natural_earth": ContextLayerMeta(
        key="natural_earth", short="Natural Earth",
        label="Country boundaries (Natural Earth 1:50m)", provider="Natural Earth",
        description="Admin-0 country polygons, used to name the countries a traced river crosses. Read from the "
                    "world-atlas 2.0.2 TopoJSON on jsDelivr; borders as Natural Earth draws them, not a position on "
                    "any dispute",
        license="public domain", redistributable=True,
        attribution="Natural Earth 1:50m admin-0 boundaries (public domain), via world-atlas 2.0.2",
        homepage="https://www.naturalearthdata.com/about/terms-of-use/",
    ),
    "global_water_watch": ContextLayerMeta(
        key="global_water_watch", short="Global Water Watch",
        label="Reservoir surface area (Global Water Watch)",
        provider="Deltares, WRI, WWF and partners",
        description="Satellite reservoir surface-area series. Linked only: the data licence is not confirmed, "
                    "so nothing is read or mirrored",
        license="unknown (not confirmed)",
        attribution="Global Water Watch",
        homepage="https://www.globalwaterwatch.earth/",
    ),
}


def source_keys() -> list[str]:
    """Sorted list of every valid source key: the single choices/validation list."""
    return sorted(SOURCES.keys())


def station_sources(variable: str | None = None) -> list[str]:
    """Keys of sources that expose a station catalog (optionally measuring ``variable``)."""
    keys = [k for k, m in SOURCES.items() if m.supports_station_lookup]
    if variable:
        keys = [k for k in keys if variable in SOURCES[k].variables]
    return sorted(keys)


def redistributable_sources() -> list[str]:
    """Keys of sources whose terms allow mirroring their observations."""
    return sorted(k for k, m in SOURCES.items() if m.redistributable)


def build_collector(source_key: str, api_key: str | None = None, **ctor_kwargs):
    """Instantiate the collector for ``source_key``.

    Imports ``aquascope.collectors`` lazily (only when actually collecting).
    ``ctor_kwargs`` carries source-specific constructor parameters (``mode=``
    for openmeteo, ``data_type=`` for the Taiwan WRA FHY/IoT sources); callers
    only pass what that source accepts. ``api_key`` is handed to the collector
    untouched so each one resolves its own env-var and demo-key fallbacks.
    """
    from aquascope import collectors as c

    factories = {
        "usgs": lambda: c.USGSCollector(api_key=api_key),
        "grdc": lambda: c.GRDCCollector(),
        "openmeteo": lambda: c.OpenMeteoCollector(mode=ctor_kwargs.get("mode", "weather")),
        "sdg6": lambda: c.SDG6Collector(),
        "ghana_gmet": lambda: c.GhanaGMetCollector(),
        "south_africa_dws": lambda: c.SouthAfricaDWSCollector(),
        "gemstat": lambda: c.GEMStatCollector(),
        "aquastat": lambda: c.AquastatCollector(),
        "wapor": lambda: c.WaPORCollector(),
        "copernicus": lambda: c.CopernicusCollector(),
        "wqp": lambda: c.WQPCollector(),
        "hubeau_hydrometrie": lambda: c.HubeauHydrometrieCollector(),
        "eu_wfd": lambda: c.EUWFDCollector(),
        "taiwan_cwa": lambda: c.TaiwanCWACollector(),
        "taiwan_moenv": lambda: c.TaiwanMOENVCollector(api_key=api_key or ""),
        "taiwan_wra_level": lambda: c.TaiwanWRAWaterLevelCollector(),
        "taiwan_wra_reservoir": lambda: c.TaiwanWRAReservoirCollector(),
        "taiwan_wra_groundwater": lambda: c.TaiwanWRAGroundwaterCollector(),
        "taiwan_wra_groundwater_daily": lambda: c.TaiwanWRAGroundwaterDailyCollector(
            zones=ctor_kwargs.get("zones"), aggregate=ctor_kwargs.get("aggregate", "monthly")
        ),
        "taiwan_wra_fhy": lambda: c.TaiwanWRAFhyCollector(data_type=ctor_kwargs.get("data_type", "water")),
        "taiwan_wra_iot": lambda: c.TaiwanWRAIoTCollector(data_type=ctor_kwargs.get("data_type", "groundwater")),
        "taiwan_datagov": lambda: c.TaiwanDataGovCollector(
            dataset_id=ctor_kwargs.get("dataset_id", "73c4c3de-4045-4765-abeb-89f9f9cd5ff0")
        ),
        "taiwan_civil_iot": lambda: c.TaiwanCivilIoTCollector(),
        "japan_mlit": lambda: c.JapanMLITCollector(),
        "korea_wamis": lambda: c.KoreaWAMISCollector(),
        "india_wris": lambda: c.IndiaWRISCollector(),
        "singapore_nea": lambda: c.SingaporeNEACollector(api_key=api_key),
        "noaa_nwps": lambda: c.NOAANWPSCollector(),
        "ireland_opw": lambda: c.IrelandOPWCollector(),
        "greece_hydroscope": lambda: c.GreeceHydroscopeCollector(),
        "greece_openhi": lambda: c.GreeceOpenhiCollector(),
        "poland_imgw": lambda: c.PolandIMGWCollector(),
        "pegelonline": lambda: c.PegelonlineCollector(),
        "camels_cl": lambda: c.CAMELSCLCollector(),
        "camels_br": lambda: c.CAMELSBRCollector(),
        "brazil_ana": lambda: c.BrazilANACollector(
            identificador=ctor_kwargs.get("identificador"), senha=ctor_kwargs.get("senha")
        ),
        "brazil_ana_rnqa": lambda: c.BrazilANARNQACollector(),
        "uk_ea": lambda: c.UKEACollector(),
        "bom": lambda: c.BOMCollector(),
        "colorado_cdss": lambda: c.ColoradoCDSSCollector(api_key=api_key),
        "canada_hydat": lambda: c.CanadaHydatCollector(),
        "argentina_ina": lambda: c.ArgentinaINACollector(),
    }
    if source_key in factories:
        return factories[source_key]()
    if source_key in _PLUGIN_COLLECTORS:
        plugin_class = _PLUGIN_COLLECTORS[source_key]
        kwargs = dict(ctor_kwargs)
        if api_key is not None:
            kwargs["api_key"] = api_key
        return plugin_class(**kwargs)
    raise ValueError(f"Unknown source {source_key!r}. Available: {source_keys()}")

@dataclass
class StationCatalog:
    """One source's station lookup result, including non-fatal warnings."""

    source: str
    stations: list[Station] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None


def _error_text(exc: BaseException) -> str:
    """``Type: message``, followed by the exceptions it was raised from.

    A collector that wraps its failures (BOM raises one ``RuntimeError`` after every parameter type failed) would
    otherwise hide the cause, so the health report could not tell an agency outage (503, timeouts) from a code fault.
    """
    text = f"{type(exc).__name__}: {exc}"
    cause, seen = exc.__cause__, 0
    while cause is not None and seen < 3:
        text += f" (from {type(cause).__name__}: {cause})"
        cause, seen = cause.__cause__, seen + 1
    return text


def station_catalogs(
    *,
    bbox: tuple[float, float, float, float] | None = None,
    variable: str | None = None,
    sources: list[str] | None = None,
    max_items: int | None = None,
    max_workers: int = 4,
    api_key: str | None = None,
) -> dict[str, StationCatalog]:
    """Ask every station-capable source for its catalog, in parallel.

    Returns one :class:`StationCatalog` per source, including the ones that
    failed (``error`` set, ``stations`` empty), so a health report can tell
    "endpoint failed" from "no stations here". Non-fatal collector warnings
    are kept separately, so ``ok`` still indicates whether the call failed.
    """
    keys = sources or station_sources(variable)
    unknown = [k for k in keys if k not in SOURCES]
    if unknown:
        raise ValueError(f"Unknown source(s) {unknown}. Available: {source_keys()}")
    keys = [k for k in keys if SOURCES[k].supports_station_lookup]
    if variable:
        keys = [k for k in keys if variable in SOURCES[k].variables]

    def one(key: str) -> StationCatalog:
        t0 = time.perf_counter()
        try:
            collector = build_collector(key, api_key=api_key)
            found = collector.stations(bbox=bbox, variable=variable, max_items=max_items)
            return StationCatalog(
                source=key,
                stations=list(found),
                seconds=time.perf_counter() - t0,
                warnings=list(getattr(collector, "station_warnings", ())),
            )
        except Exception as exc:  # noqa: BLE001 - one bad source must not sink the others
            logger.warning("[%s] station lookup failed: %s", key, exc)
            return StationCatalog(source=key, error=_error_text(exc), seconds=time.perf_counter() - t0)

    if not keys:
        return {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(keys)))) as pool:
        results = list(pool.map(one, keys))
    return {r.source: r for r in results}


def find_stations(
    *,
    bbox: tuple[float, float, float, float] | None = None,
    variable: str | None = None,
    sources: list[str] | None = None,
    max_items: int | None = None,
    max_workers: int = 4,
    api_key: str | None = None,
) -> list[Station]:
    """Stations from every catalog-capable source, flattened.

    ``bbox`` is ``(west, south, east, north)`` in WGS84 degrees. Failed sources
    are logged and skipped; use :func:`station_catalogs` when you need the
    per-source outcome.
    """
    catalogs = station_catalogs(
        bbox=bbox, variable=variable, sources=sources, max_items=max_items, max_workers=max_workers, api_key=api_key
    )
    out: list[Station] = []
    for key in sorted(catalogs):
        out.extend(catalogs[key].stations)
    return out
