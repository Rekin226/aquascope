# Read SWOT observations with the shared Hydrocron client

`aquascope.hydrocron.swot_observations` implements the Hydrocron client subtask
of [#788](https://github.com/Rekin226/aquascope/issues/788). It reads Version D
river reaches and prior lakes directly from NASA PO.DAAC, without an Earthdata
login or API key. The Explorer has an NZ pilot river card and the stage/flow
comparison below. Lake cards and the evidence ladder remain separate work.

```python
from aquascope.hydrocron import swot_observations

result = swot_observations(
    "63470800171", "2024-07-01T00:00:00Z", "2024-07-26T00:00:00Z"
)
print(result["observations"])
```

Use a SWORD reach ID (11 digits) or `feature="PriorLake"` with a PLD lake ID
(10 digits), as strings. These are not GEOGLOWS IDs. Times must be valid UTC
timestamps with seconds, in the format shown above. The result includes its
request URL and observations with `time`, `wse`, `wse_uncertainty`, `area_total`,
`quality_flag` and provider `units`. Missing measurements and dates become
`None`; negative elevations remain valid. No discharge is requested or inferred.

The client preserves all quality flags, including degraded observations; the
caller must consult the [provider's field definitions](https://podaac.github.io/hydrocron/user-guide/fields/)
before selecting observations for analysis. Lake and river flags are separate
fields and must not be assumed interchangeable. Water-surface elevation is not
river discharge, reservoir storage or flood depth.

Successful replies use `CachedHTTPClient` with a five-minute cache under
`data/cache/hydrocron`; an existing client can be passed as `client=`. HTTP and
transport failures propagate. The provider's specific HTTP 400 no-results reply
returns `status="no_observations"` and an empty list. This does not establish
that the ID exists: an unknown ID and an empty time window can have that same
response. Other HTTP 400 replies remain errors. Failed requests are not cached.

The Explorer worker exposes the same Python function through its normal call
protocol, including the light worker. In an Explorer module:

```javascript
import { callLightCancelable } from "./worker-client.js?v=__BUILD__";

const { promise } = callLightCancelable("hydrocron", {
  feature: "Reach",
  feature_id: "63470800171",
  start_time: "2024-07-01T00:00:00Z",
  end_time: "2024-07-26T00:00:00Z",
});
const result = await promise;
```

The existing Pyodide HTTP adapter makes browser requests; credentials are not
configured. Small recorded-response tests run without network access. Source
and recording details accompany `tests/fixtures/hydrocron/README.md`.

## Compare river levels with daily simulated flow

On a matched NZ pilot reach, **Compare past year with simulated daily flow**
requests one year of SWOT observations only when clicked. The existing 90-day
water-level table stays separate. The comparison uses the same GEOGLOWS reach's
full daily retrospective series in the Python worker, never the downsampled
plot or a nearby gauge chosen by distance. The worker verifies the screened NZ
GEOGLOWS-to-SWORD mapping again before pairing the records.

The experimental `aquascope.swot_flow.compare_stage_flow(response, daily_flow,
flow_unit="m3/s")` also works offline with a Reach response from the shared client
and a daily `pd.Series` whose index identifies UTC dates (naive dates mean UTC).
Its caller must establish that the flow record represents the same reach.
PriorLake responses are rejected because their `quality_f` has different semantics.

Only river `reach_q=0` passes enter by default. This is AquaScope's conservative
screening policy, using the [PO.DAAC quality definitions](https://podaac.github.io/tutorials/notebooks/datasets/SWOT_quality_flag_demo.html);
The card's quality-policy selector or Python callers can explicitly include 1 (suspect) and 2 (degraded) using
`quality_flags=(0, 1, 2)`. Bad (3), unknown and missing flags are not used.
Raw flags, accepted counts, source identifiers and URLs remain in the result.

Pairing uses exact UTC calendar dates: selected same-day passes are averaged
to one elevation and one pair; no missing day is filled. The daily flow record
must have at most one observation per UTC day. Elevation is in metres and flow
in m3/s; incompatible units are rejected. Negative elevations and zero flow
are valid; non-finite measurements and provider fill values are excluded.

The result reports its requested window, actual paired dates and pair count.
The default `min_pairs=10` is AquaScope's configurable exploratory display policy,
not a significance threshold. Short or constant series return no correlation.
Pearson r retains its sign and compares deviations from each paired sample's
mean. It does **not** remove seasonality or trend and has no inferential p-value.
Association is not model accuracy, causality or a rating curve; SWOT elevation
does not measure the simulated discharge. A requested year with few common
good-quality dates correctly remains insufficient, even if the simulation's
latest date precedes the requested end.
