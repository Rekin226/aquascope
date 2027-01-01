# Hydrocron recorded responses

Unmodified responses recorded on 2026-12-01 from NASA PO.DAAC Hydrocron.
Requests sent `Accept: application/json`, `output=geojson&compact=false`, with
no key or authentication. All returned `Access-Control-Allow-Origin: *`.

| File | Feature / ID | Window (UTC) | HTTP status |
| --- | --- | --- | --- |
| reach.json | Reach / 63470800171 | 2024-07-01T00:00:00Z to 2024-07-26T00:00:00Z | 200 |
| lake.json | PriorLake / 6350036102 | same | 200 |
| empty.json | Reach / 63470800171 | 2024-07-04T00:00:00Z to 2024-07-04T01:00:00Z | 400 |

Reach requests used collection `SWOT_L2_HR_RiverSP_D` and fields
`reach_id,time_str,wse,wse_u,reach_q`. The lake request used
`SWOT_L2_HR_LakeSP_D` and `lake_id,time_str,wse,wse_u,area_total,quality_f`.
The empty response means no observations were returned for the ID/window;
the same message can be returned for an unknown ID.

Endpoint: https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries

Source: NASA/CNES SWOT, distributed by NASA PO.DAAC. The files retain provider
quality flags and units. NASA's [data publication guidance](https://pub.earthdata.nasa.gov/data_publication_guidelines)
describes its full and open data sharing; retain source attribution when reusing these fixtures.
See the [Hydrocron request contract](https://podaac.github.io/hydrocron/timeseries/)
and [field definitions](https://podaac.github.io/hydrocron/user-guide/fields/).

Tests that change fill values, IDs or response shape use copies of these
recordings and are synthetic controls, not additional observations.
