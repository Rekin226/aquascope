# Data Sources

AquaScope ships **40 collectors** that normalise water data into typed Pydantic records. One API call per source, one schema across the toolkit.

Most sources emit point observations and share the unified `water_data` schema (`WaterQualitySample`, `WaterLevelReading`, `ReservoirStatus`). Three aggregate/gridded sources use purpose-built record types that match their data shape: **FAO AQUASTAT** returns country-level `AquastatRecord`, **UN SDG 6** returns `SDG6Indicator`, and **FAO WaPOR** returns gridded `WaPORObservation`.

To request a new source, open an [issue](https://github.com/Rekin226/aquascope/issues/new/choose) using the *New Data Source Request* template, or join the [Discussion](https://github.com/Rekin226/aquascope/discussions) thread on data-source priorities.

---

## Data Quality Flags

- **Schema:** `aquascope.schemas.water_data.Quality` — a harmonized
  `approved` / `provisional` / `estimated` / `suspect` / `unknown`
  enum, plus a verbatim `quality_raw` string, on `StreamflowReading`,
  `WaterLevelReading`, `ClimateReading` and `WaterQualitySample`.
  Every collector defaults to `unknown` until it has its own mapping.

- **Mapped so far:** USGS (`aquascope.collectors.usgs`) — reference
  implementation; Environment Agency (`aquascope.collectors.uk_ea`).

- **Not yet mapped:** every other collector. Each is a good first
  issue against the USGS mapping as the template — see [#374](https://github.com/Rekin226/aquascope/issues/374).

- **Archive:** `series_to_csv_gz` / `read_csv_gz` in
  `aquascope.archive.observations` can write and read an optional
  `quality` column (`date,value,quality`). Callers that omit `quality`
  still produce legacy `date,value` files; `include_quality=True` on
  read fills missing columns with `unknown`. The weekly harvest still
  writes `date,value` only: `fetch_series` does not yet return
  per-timestamp quality, and mixed-quality daily aggregation is
  undefined — wiring that through harvest is a follow-up.

| Source | Raw field(s) | Maps to |
| :--- | :--- | :--- |
| USGS (Water Data OGC API v1, keyed or keyless) | `approval_status` ("Approved"/"Provisional"), `qualifier` (a list such as `["ESTIMATED"]` or `["ICE"]`) | `approved` / `provisional`; a qualifier mentioning ice or estimation overrides to `suspect` / `estimated`. Older single-letter codes ("A", "P", "e") still map the same way |
| Environment Agency (England) | `quality` ("Good", "Unchecked", "Estimated", "Suspect", "Missing"), `completeness`, sub-daily counts (`valid`, `invalid`, `missing`) | `quality` maps to `approved` ("Good"), `provisional` ("Unchecked"), `estimated` ("Estimated"), `suspect` ("Suspect"), `unknown` ("Missing"); `completeness` and sub-daily counts are preserved in `quality_raw` |
| BoM Water Data Online | not yet mapped | `unknown` |
| Hub'Eau | not yet mapped | `unknown` |
| Taiwan sources | not yet mapped | `unknown` |
| *(everyone else)* | not yet mapped | `unknown` |

---

## Sources

| Source | `--source` | Region | Data Types | API | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| [Taiwan CWA CODIS](https://codis.cwa.gov.tw) | `taiwan_cwa` | Taiwan | Daily climate: rainfall, temperature, humidity, radiation, wind | REST | ✅ |
| [Taiwan MOENV](https://data.moenv.gov.tw) | `taiwan_moenv` | Taiwan | River / tap water quality, RPI | REST | ✅ |
| [Taiwan WRA water level](https://opendata.wra.gov.tw) | `taiwan_wra_level` | Taiwan | River and canal water level | REST | ✅ |
| [Taiwan WRA reservoirs](https://opendata.wra.gov.tw) | `taiwan_wra_reservoir` | Taiwan | Reservoir storage, inflow, release | REST | ✅ |
| [Taiwan Civil IoT](https://sta.colife.org.tw) | `taiwan_civil_iot` | Taiwan | Real-time sensors (level, flow, rain) | SensorThings | ✅ |
| [Taiwan WRA FHY](https://fhy.wra.gov.tw) | `taiwan_wra_fhy` | Taiwan | Real-time water level, rainfall, discharge | REST | ✅ |
| [Taiwan WRA IoT](https://iot.wra.gov.tw) | `taiwan_wra_iot` | Taiwan | Groundwater level, rainfall accumulation | REST | ✅ |
| [Taiwan data.gov.tw](https://data.gov.tw) | `taiwan_datagov` | Taiwan | Real-time river + groundwater level | REST | ✅ |
| [Taiwan WRA groundwater (annual)](https://opendata.wra.gov.tw) | `taiwan_wra_groundwater` | Taiwan | Annual groundwater levels + well metadata (992 wells, 1992–) | REST | ✅ |
| [Taiwan WRA groundwater (daily)](https://gweb.wra.gov.tw) | `taiwan_wra_groundwater_daily` | Taiwan | Daily groundwater levels from the gweb HydroInfo portal | REST | ✅ |
| [USGS](https://api.waterdata.usgs.gov) | `usgs` | USA | Streamflow, water quality, gage height | OGC | ✅ |
| [NOAA NWPS](https://api.water.noaa.gov/nwps/v1/) | `noaa_nwps` | USA | Streamflow observations, location metadata | REST | ✅ |
| [Water Quality Portal](https://waterqualitydata.us) | `wqp` | USA | Integrated WQ from 400+ agencies | REST / CSV | ✅ |
| [GEMStat](https://gemstat.org) | `gemstat` | Global | Freshwater quality (170+ countries) | Zenodo | ✅ |
| [UN SDG 6](https://sdg6data.org) | `sdg6` | Global | SDG 6 indicators (6.1.1 – 6.6.1) | REST | ✅ |
| [OpenMeteo](https://open-meteo.com) | `openmeteo` | Global | Weather (temp, precip, wind, solar) | REST | ✅ |
| [Copernicus EWDS](https://ewds.climate.copernicus.eu) | `copernicus` | Global | GloFAS river discharge | EWDS API | ✅ |
| [FAO AQUASTAT](https://data.apps.fao.org/aquastat/) | `aquastat` | Global | Country-level water withdrawal, irrigation | BigQuery CSV API | ✅ |
| [FAO WaPOR](https://www.fao.org/in-action/remote-sensing-for-water-productivity) | `wapor` | Global | Satellite ET, biomass, water productivity | REST | ✅ |
| [EU WFD](https://www.eea.europa.eu) | `eu_wfd` | Europe | Water Framework Directive status | REST | ✅ |
| [Hub'Eau](https://hubeau.eaufrance.fr/api/v2/hydrometrie) | `hubeau_hydrometrie` | France | River water level, discharge | REST | ✅ |
| [PEGELONLINE](https://www.pegelonline.wsv.de/webservice/dokuRestapi) | `pegelonline` | Germany | River water level, discharge | REST | ✅ |
| [OpenHi.net](https://openhi.net) | `greece_openhi` | Greece | Live 15-min discharge, stage, rainfall, climate, water quality | Enhydris 3 REST | ✅ |
| [Greece Hydroscope](https://hydroscope.gr) | `greece_hydroscope` | Greece | Daily river stage, monthly discharge, rainfall (1904-2019) | Enhydris REST | ✅ |
| [IMGW-PIB](https://danepubliczne.imgw.pl) | `poland_imgw` | Poland | Daily stage and discharge from 1951, live network state with alarm and warning stages, water temperature | REST + zipped CSV archive | ✅ |
| [Japan MLIT](https://www1.river.go.jp/) | `japan_mlit` | Japan | Not offered: the Water Information Database disallows `/water-inf-app/` for every crawler and points programmatic users at the paid 水防災オープンデータ service | — | ❌ |
| [Korea WAMIS](https://www.wamis.go.kr) | `korea_wamis` | Korea | Hydrology, dam operations | REST | ✅ |
| [India WRIS](https://indiawris.gov.in) | `india_wris` | India | River water level | REST | ✅ |
| [GRDC](https://zenodo.org/records/19126732) | `grdc` | Global | River discharge (in-situ gauges + RSEG satellite) | Zenodo / Dataverse | ✅ |
| [Canada HYDAT](https://api.weather.gc.ca/collections/hydrometric-daily-mean) | `canada_hydat` | Canada | Historical daily mean discharge | OGC API | ✅ |
| [CAMELS-CL](https://www.cr2.cl/camels-cl/) | `camels_cl` | Chile | Daily observed streamflow, catchment attributes | ZIP / CSV | ✅ |
| [CAMELS-BR](https://doi.org/10.5281/zenodo.3709337) | `camels_br` | Brazil | Daily observed streamflow, catchment attributes | ZIP / CSV | ✅ |
| [ANA Hidroweb](https://www.snirh.gov.br/hidroweb/) | `brazil_ana` | Brazil | Telemetric streamflow, stage, rainfall | REST | ✅ |
| [ANA RNQA water quality](https://qualidadedaagua.ana.gov.br/) | `brazil_ana_rnqa` | Brazil | Annual mean/min/max of DO, BOD, turbidity, total phosphorus, E. coli, IQA | REST | ✅ |
| [Ireland OPW](https://waterlevel.ie) | `ireland_opw` | Ireland | River / lake water level (15-min resolution) | GeoJSON / CSV | ✅ |
| [Environment Agency (England)](https://environment.data.gov.uk) | `uk_ea` | England (UK) | River and groundwater levels, river flow, rainfall data | REST | ✅ |
| [BOM Water Data Online](http://www.bom.gov.au/waterdata/) | `bom` | Australia | Streamflow, water level, storage, groundwater level | KISTERS WISKI (KiWIS) | ✅ |
| [Ghana GMet WIS2](https://wis2.meteo.gov.gh/oapi/) | `ghana_gmet` | Ghana | Hourly station precipitation | OGC API / GeoJSON | ✅ |
| [South Africa DWS](https://www.dws.gov.za/Hydrology/) | `south_africa_dws` | South Africa | Verified river discharge, water level | HTML / text | ✅ |
| [Colorado DWR/CDSS](https://dwr.state.co.us/Rest/GET/Help) | `colorado_cdss` | Colorado, USA | State telemetry streamflow observations | REST | ✅ |

---

## Quality Metadata Survey

What each agency publishes about the quality of a single observation, and whether AquaScope keeps it ([#438](https://github.com/Rekin226/aquascope/issues/438)). How a collector maps these onto AquaScope's own codes is in [Data Quality Flags](#data-quality-flags). Values are quoted as the agency publishes them; a meaning is given only where the agency documents one. Rows are added a few sources at a time; sources not listed yet have not been surveyed.

| `--source` | Field(s) | Values and what they mean | Where documented | We read it? |
| :--- | :--- | :--- | :--- | :---: |
| `usgs` | `approval_status`, `qualifier` | `approval_status`: `Approved` (review completed, approved for publication) or `Provisional` (subject to revision). `qualifier`: qualifiers on the observation, "for instance if a sensor may have been impacted by ice or if values were estimated"; no list of codes is published. Responses carry a list, e.g. `["ESTIMATED"]` or `["ESTIMATED", "ICE"]` | [OGC API daily queryables](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/queryables?f=json), [provisional data statement](https://waterdata.usgs.gov/provisional-data-statement/) | yes |
| `uk_ea` | `quality`, `completeness`, `valid` / `invalid` / `missing`, `qcode` | `quality`: `Good`, `Estimated`, `Suspect`, `Unchecked`, `Missing` (listed without definitions; a `Missing` reading has no value). `completeness`: `Complete` / `Incomplete`, "whether the value is based on complete data or not". `valid` / `invalid` / `missing`: the share of the sub-daily points behind an aggregate (e.g. a daily mean) that were valid, invalid or missing (see the note on units below). `qcode`: "other qualifiers for this reading", e.g. `Edited`, `WithinRating`, `NoRating`, `BeyondUpperLimit`, `Dry`, `Snow`, `Trace` (names only, no definitions) | [Hydrology API reference](https://environment.data.gov.uk/hydrology/doc/reference) | partly: not `qcode` |
| `aquastat` | `Symbol`, `IsAggregate` | `Symbol`: `A` (official), `I` (imputed), `E` (estimate), `X` (export), `W` (WaPOR) — the agency's own note on how a value was produced. `IsAggregate`: whether the row is an aggregate rather than a single country. The retired FAOSTAT endpoint ([#167](https://github.com/Rekin226/aquascope/issues/167)) is replaced by the AQUASTAT portal export, which carries both columns | [AQUASTAT bulk export](https://data.apps.fao.org/aquastat/) | no |
| `japan_mlit` | `属性`, `暫定フラグ` | `属性`: `0` 有効, `1` 欠測, `2` 推定値, `3` 閉局, `8` 工事中水位 — the agency's own legend, quoted from the `凡例.txt` served beside every export. `暫定フラグ`: `*` marks a 暫定値 (provisional reading); a confirmed value carries an empty cell. The export also writes `-9999` for a missing reading and `24:00` for the midnight that closes a day | [Water Information System](https://www1.river.go.jp/) | yes |
| `taiwan_civil_iot` | unknown | Endpoint moved from `sta.ci.taiwan.gov.tw` to `sta.colife.org.tw` ([#176](https://github.com/Rekin226/aquascope/issues/176)); the quality metadata of the new endpoint has not been surveyed yet | not verified | no |

Notes, checked on 2026-10-22:

- **USGS.** The queryables schema types `qualifier` as a string with the example `Ice`, but responses return a list of upper-case codes. The example response on the [API documentation page](https://api.waterdata.usgs.gov/docs/ogcapi/) spells the field `approvals_status` and shows a list (`["Approved"]`); responses use `approval_status` with a single string. The collector also accepts older single-letter codes (`A`, `P`, `e`) as a fallback; none appeared in the responses checked.
- **UK EA counts.** The reference calls `valid`, `invalid` and `missing` a "percentage", but they come back as strings that sum to `10000` in every reading checked (`10000/0/0`, `8021/0/1979`, `3646/0/6354`). That looks like hundredths of a percent; the Environment Agency does not say so. On the 15-minute measure checked, readings carried `quality` (and `qcode` when set) but no counts or `completeness`.
- **UK EA `Incomplete` with `0/0/0`.** Many `Good` + `Incomplete` days come back with all three counts `0`: there is no sub-daily record behind them (older digitised data), so this is not a partial day ([#485](https://github.com/Rekin226/aquascope/pull/485)).
- **UK EA `qcode`.** The reference lists the values under the name `qflag` in its prose but `qcode` in its property table. Responses use `qcode` (`Edited` on a 15-minute flow reading in 2024). `Checked` and `Rejected` do not occur in the published or observed vocabulary.

---

## Regional source survey · Ghana

Checked 31 December 2026 UTC for [#446](https://github.com/Rekin226/aquascope/issues/446).
The public pages checked below did not establish
a downloadable Ghanaian river stage or discharge series.

| Agency in Ghana | Observations | Access checked | Reuse |
| --- | --- | --- | --- |
| [Ghana Hydrological Authority](https://hydro.gov.gh/hydrology/) | River levels and streamflow | The Hydrology Unit and [services page](https://hydro.gov.gh/our-services/) describe monitoring. No public observation endpoint found there. | Key requirements and redistribution terms unknown. |
| [Water Resources Commission](https://wrc.gov.gh/ova_sev/data-collect-coalate-disseminate-data/) | Water quality | [Request form for non-staff](https://wrc.gov.gh/ova_doc/water-quality-data-request-form/). The download is a form. No public API found on these pages. | [Page 2 of the form](https://wrc.gov.gh/wp-content/uploads/2025/07/Water-Quality-Data-Request-Form.pdf#page=2) requires prior written consent to modify or redistribute the requested data. |
| [Ghana Meteorological Agency](https://wis2.meteo.gov.gh/oapi/collections?f=html) | Hourly precipitation at fixed land stations | WIS2 SYNOP, GeoJSON, no account or key needed for the call below. [GMet collector](#ghana-gmet-hourly-precipitation). | [Dataset metadata](https://wis2.meteo.gov.gh/oapi/collections/discovery-metadata/items/urn%3Awmo%3Amd%3Agh-gmet%3Acore.surface-based-observations.synop?f=json) marks this collection as core. The [WMO Unified Data Policy](https://public.wmo.int/wmo-unified-data-policy) allows use, reuse and sharing of core data without charge or conditions. |

To check recent precipitation, request five observations from the [GMet API](https://wis2.meteo.gov.gh/oapi/openapi?f=json).

```bash
curl -fsS 'https://wis2.meteo.gov.gh/oapi/collections/urn:wmo:md:gh-gmet:core.surface-based-observations.synop/items?f=json&name=total_precipitation_or_total_water_equivalent&limit=5&sortby=-reportTime'
```

Read the accumulation interval in `properties.phenomenonTime`. For example,
a query for station `0-288-0-65464` between 25 and 26 December 2026 at midnight
UTC returned **25 reports**. The first one covered 23:00–00:00 starting on
24 December. The remaining 24 covered 25 December. Keep measured zeros and
leave missing hours unknown. The feed can change as reports arrive.

---

## API Keys — what you need before collecting

| Source | Key required? | How to get one |
| :--- | :---: | :--- |
| Taiwan MOENV | Recommended | [Register](https://data.moenv.gov.tw/en/apikey) — free |
| Taiwan WRA / Civil IoT | No | Open access |
| USGS | Optional (raises the rate limit) | [Request](https://api.waterdata.usgs.gov/signup/), free |
| NOAA NWPS | No | Open access |
| Water Quality Portal | No | Open access |
| GEMStat | No | Open access via Zenodo |
| UN SDG 6 | No | Open access |
| OpenMeteo | No | Open access |
| Copernicus EWDS | **Yes** | [Register](https://ewds.climate.copernicus.eu/how-to-api) — free |
| FAO AQUASTAT / WaPOR | No | Open access (CC BY 4.0) |
| EU WFD | No | Open access |
| Hub'Eau | No | Open access |
| PEGELONLINE | No | Open access |
| Japan MLIT / Korea WAMIS | No | Open access; Japan MLIT is not read because its robots.txt disallows the data path |
| Ghana GMet | No | WIS2 core SYNOP precipitation |
| South Africa DWS | No | Open access; provider backend availability varies |
| CAMELS-CL | No | Open access |
| CAMELS-BR | No | Open access via Zenodo |
| Ireland OPW | No | Open access via waterlevel.ie |
| Greece Hydroscope | No | Open access via hydroscope.gr |
| Greece OpenHi.net | No | Open access via system.openhi.net (CC BY-SA 4.0) |
| Environment Agency (England) | No | Open access |
| BOM Water Data Online | No | Open access |
| Colorado DWR/CDSS | No | Open access |

---

## Adding a new source

Want to add your country's water data? See the contributor guide: [adding a data source](guides/adding_data_source.md).

## Ghana GMet hourly precipitation

`GhanaGMetCollector` reads recent hourly precipitation from the Ghana Meteorological
Agency's [WIS2 SYNOP feed](https://wis2.meteo.gov.gh/oapi/openapi?f=json). No key
is needed. Filter by WIGOS station ID and inclusive UTC **report dates**. Either
date can be omitted. Older reports can drop out of the feed.

```python
from aquascope.collectors import GhanaGMetCollector

rows = GhanaGMetCollector().collect(station_id="0-288-0-65464")
for row in rows:
    print(row.sample_datetime, row.value, row.unit, row.remark)
```

```bash
aquascope collect --source ghana_gmet --station-id 0-288-0-65464
```

Each `ClimateReading` records `rainfall_mm` in mm of water equivalent (1 kg/m²
equals 1 mm). `sample_datetime` is the UTC end of the hour. The original
`phenomenonTime` interval is in `remark`. For a day's rainfall, include the
hour **ending at the next midnight** and exclude the report at the day's opening
midnight. Request the next report date too. Count distinct intervals before
summing. A missing hour stays missing, even if every observed value was zero.

The collector caches pages for an hour and requests at most five pages of
1,000 features each. If that cannot cover the result, narrow the query by date
or station. The Ghana survey above links the
dataset's core designation and the WMO policy. Suggested credit is “Ghana
Meteorological Agency, WIS2 gh-gmet core SYNOP” with the retrieval date.

## South Africa DWS Verified Hydrology

- **Source type:** `south_africa_dws`
- **Coverage:** South African river gauges — verified daily mean discharge and point water level
- **Collector:** `aquascope.collectors.south_africa_dws.SouthAfricaDWSCollector`
- **Authentication:** None

DWS stations are addressed by the agency gauge code, for example `C1H001`.
The collector calls the deterministic `Verified/HyData.aspx` interface and
normalises daily mean discharge (`D_AVG_FR`) to `StreamflowReading` and point
water level (`COR_LEVEL`) to `WaterLevelReading`.

```python
from aquascope.collectors import SouthAfricaDWSCollector

collector = SouthAfricaDWSCollector()
flow = collector.collect(
    station_id="C1H001",
    variable="discharge",
    start_date="2026-01-20",
    end_date="2026-01-21",
)
levels = collector.collect(
    station_id="C1H001",
    variable="water_level",
    days=7,
)
```

From the CLI:

```bash
aquascope collect --source south_africa_dws --station C1H001 \
  --variable discharge --start-date 2026-01-20 --end-date 2026-01-21

aquascope collect --source south_africa_dws --station C1H001 \
  --variable water_level --days 7
```

**Provider availability boundary:** DWS can return an application-level
Kisters `ScriptServerODBC` failure inside an HTTP 200 response. The collector
checks the body and raises a clear `RuntimeError`; it never interprets that
error page as valid hydrological data. Caching is therefore disabled by
default for this collector. A successful live collection still depends on the
DWS/Kisters backend being healthy.

DWS terms are verified from the NIWIS disclaimer: data may be used for academic,
research or personal purposes and must not be resold; the source stays
non-redistributable, so the open archive must not mirror the observations.

## PEGELONLINE (Germany)

- **Source type:** `pegelonline`
- **Coverage:** German federal waterways — water level (`W`) and discharge (`Q`)
- **Collector:** `aquascope.collectors.pegelonline.PegelonlineCollector`

PEGELONLINE stations should be addressed by UUID. The upstream service keeps
raw measurements for only the most recent **31 days**, so the collector rejects
larger relative windows instead of returning a misleading partial result.

**Usage:**
```python
from aquascope.collectors import PegelonlineCollector

collector = PegelonlineCollector()
readings = collector.collect(
    station_id="593647aa-9fea-43ec-a7d6-6476a76ae868",  # Bonn
    days=7,
)
```

From the CLI:
```bash
# Both water level and discharge (when the station publishes both)
aquascope collect --source pegelonline \
  --station 593647aa-9fea-43ec-a7d6-6476a76ae868 --days 7

# Discharge only
aquascope collect --source pegelonline \
  --station 593647aa-9fea-43ec-a7d6-6476a76ae868 --timeseries Q
```

## BOM Water Data Online (Australia)

- **Source type:** `bom`
- **Coverage:** Australia — streamflow, water level, storage, and groundwater level from ~8,000 gauging stations
- **Collector:** `aquascope.collectors.bom.BOMCollector`

BOM stations are addressed by AWRC station number. The collector resolves
the underlying KISTERS WISKI `ts_id` for a station/parameter combination
(defaulting to the quality-checked merged daily mean time series) before
fetching values. Discharge, quality, and rainfall parameters normalise to
`WaterQualitySample`; level-type parameters (`Water Course Level`,
`Storage Level`, `Ground Water Level`) normalise to `WaterLevelReading`.

**Usage:**
```python
from aquascope.collectors import BOMCollector

collector = BOMCollector()

# Discharge -- confirmed working with the default time-series name.
samples = collector.collect(
    station_id="410001",  # Murrumbidgee River at Wagga Wagga
    parameter_type="Water Course Discharge",
    days=30,
)

# Water level -- confirmed working. Note: not every station maintains a
# discharge series (see below), but level is broadly reliable.
levels = collector.collect(
    station_id="409001",  # Murray River at Albury (Union Bridge)
    parameter_type="Water Course Level",
    days=30,
)
```

From the CLI:
```bash
aquascope collect --source bom --station 410001 --days 30
aquascope collect --source bom --station 409001 --parameter-type "Water Course Level" --days 30
```

`aquascope.explore.fetch_series("bom", ...)` reads the quality-checked daily
mean (`DMQaQc.Merged.DailyMean.24HR`) for the requested window, discharge first
and `Water Course Level` when the gauge has no discharge series (A4261794 carries
level only). That series trails real time by weeks. KiWIS answers a cross-origin
request with 403, so the Explorer cannot call BOM from the browser and says so.

**Known data-availability quirks (verified against the live API):**

- **Not every station has a populated discharge series.** BOM publishes a
  `Water Course Discharge` parameter entry for most stations, but on
  regulated rivers with locks/weirs the merged daily-mean series can be
  entirely `None`, and even the raw continuous series can hold a constant
  placeholder value (observed: `0.0` with quality code `210`) rather than
  real readings. This collector already filters out `None` values, so a
  call against such a station simply returns an empty list rather than
  fabricated zeros — but it's worth checking `Water Course Level` for that
  station instead, since level is usually maintained even when discharge
  isn't.
- **Daily-mean naming varies by station.** Some stations only populate
  `DMQaQc.Merged.DailyMean.24HR` (calendar day), others also/instead
  populate `DMQaQc.Merged.DailyMean.09HR` (the 9am-to-9am Australian
  hydrological day). The collector defaults to `24HR`; pass
  `ts_name="DMQaQc.Merged.DailyMean.09HR"` if a station's `24HR` series
  comes back empty.

## GRDC (Global Runoff Data Centre)

**Source type:** `grdc`
**Coverage:** Global river discharge — in-situ gauge stations + satellite discharge estimates
**Collector:** `aquascope.collectors.grdc.GRDCCollector`

Two `source_type` values, both required for downstream filtering (e.g. Prediction
in Ungauged Basins, #53):

- `in_situ` — curated gauge-station subset published on Zenodo
  ([record 19126732](https://zenodo.org/records/19126732)).
  **License: CC BY-NC 4.0 — non-commercial use only, attribution required.**
- `satellite` — RSEG remote-sensing discharge extension, published on DaRUS
  ([doi:10.18419/darus-3558](https://doi.org/10.18419/darus-3558)).

The classic GRDC portal (grdc.bafg.de) requires an email request-form with ~24h
turnaround and is not used by this collector — both sources above are directly
downloadable.

SAEM (a second satellite extension, [doi:10.18419/darus-4475](https://doi.org/10.18419/darus-4475))
is not yet integrated — planned as a follow-up.

**Usage:**
```python
from aquascope.collectors import GRDCCollector

collector = GRDCCollector()
in_situ = collector.collect(source_type="in_situ")
satellite = collector.collect(source_type="satellite")
```

From the CLI:
```bash
aquascope collect --source grdc                    # in-situ gauges (default)
aquascope collect --source grdc --mode satellite   # RSEG satellite estimates
```

## CAMELS-CL (Chile)

- **Source type:** `camels_cl`
- **Coverage:** Chile — daily observed streamflow and catchment attributes for 516 catchments
- **Collector:** `aquascope.collectors.camels_cl.CAMELSCLCollector`

**Usage:**
```python
from aquascope.collectors import CAMELSCLCollector

collector = CAMELSCLCollector()
readings = collector.collect(station_ids=["1001001"])
```

## CAMELS-BR (Brazil)

- **Source type:** `camels_br`
- **Coverage:** Brazil — daily observed streamflow and catchment attributes for 897 catchments
- **Collector:** `aquascope.collectors.camels_br.CAMELSBRCollector`

**Usage:**
```python
from aquascope.collectors import CAMELSBRCollector

collector = CAMELSBRCollector()
readings = collector.collect(station_ids=["10500000"])
```

From the CLI:
```bash
aquascope collect --source camels_br --station-ids 10500000
```

## ANA Hidroweb (Brazil)

- **Source type:** `brazil_ana`
- **Coverage:** Brazil — telemetric streamflow (discharge), stage (water level) and rainfall from ANA's national hydrometeorological network
- **Collector:** `aquascope.collectors.brazil_ana.BrazilANACollector`
- **Auth:** Free ANA account (CPF/CNPJ + password). ANA's own docs list two request addresses for two different services — hidro@ana.gov.br for the modern HidroWebService API used here, telemetria@ana.gov.br for the legacy SOAP service's CotaOnline options — so try hidro@ana.gov.br first and confirm against https://www.ana.gov.br/hidrowebservice/swagger-ui.html. Resolved from `ANA_HIDROWEB_IDENTIFICADOR` / `ANA_HIDROWEB_SENHA` environment variables, or passed to the constructor. The station catalog (`.stations()`) works without credentials — only time-series requests need them.

**Usage:**
```python
from aquascope.collectors import BrazilANACollector

collector = BrazilANACollector(identificador="00000000000", senha="...")

# Public station catalog (no credentials needed)
stations = collector.stations()

# Telemetric time series (credentials required)
readings = collector.collect(station_ids=["15400000"], days=30)

# Conventional-network daily record, decades long (no credentials needed)
readings = collector.collect(station_ids=["58880001"], mode="historical", variables=("discharge",))
```

`aquascope.explore.fetch_series("brazil_ana", ...)`, which the Explorer and the
Studio read records through, uses the conventional network: daily discharge,
then stage, for the requested window, with the reviewed (Consistido) month
preferred over the provisional (Bruto) one. It is published in batches months
behind real time, and a station on the telemetric or water-quality networks only
(80360600 CUBATÃO is a CETESB water-quality station) has no record there.

From the CLI:
```bash
aquascope collect --source brazil_ana --station-ids 15400000
```

## ANA RNQA water quality (Brazil)

- **Source type:** `brazil_ana_rnqa`
- **Coverage:** Brazil — annual mean, minimum and maximum of dissolved oxygen, BOD, turbidity, total phosphorus, *E. coli* and the IQA index at the national water-quality network's stations, 1978–2021 (*E. coli* to 2020)
- **Collector:** `aquascope.collectors.brazil_ana_rnqa.BrazilANARNQACollector`
- **Auth:** None. The data is served by the public SNIRH ArcGIS FeatureServer `SPR/Indicadores_Qualidade_v31072023`, which backs https://qualidadedaagua.ana.gov.br/. The endpoint is undocumented and ANA has not confirmed it is supported or stable.
- **Output:** `WaterQualityAnnualSummary`, one row per station, parameter and year. These are yearly aggregates, not individual samples, so they are deliberately not `WaterQualitySample`, and the WHO screen and WQI indices do not read them. Sample-level RNQA results are only available through the credentialed HidroWebService.
- **Notes:** layers are paged with `resultOffset`, 100 rows at a time with a 120 s read timeout, because a full 1000-row page of these wide rows can time out; a full pull of one layer takes several minutes (dissolved oxygen: about 41,500 records for 4,770 stations in roughly 7 minutes). Station codes such as `88027000 ou GER69` keep the first code as `station_id` and the rest in `alt_ids`. IQA has no unit. Values are passed through as ANA publishes them, with no quality filtering: in the DO layer, 44 of about 41,500 records exceed 20 mg/L (up to 144.2), which looks like entry errors at a few dozen stations (mostly 2018–2021), so screen the statistics before relying on extremes.

**Usage:**
```python
from aquascope.collectors import BrazilANARNQACollector

collector = BrazilANARNQACollector()
summaries = collector.collect(parameters=["DO", "IQA"], station_ids=["88045000"])
```
