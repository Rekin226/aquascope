# Read SWOT observations with the shared Hydrocron client

`aquascope.hydrocron.swot_observations` implements the Hydrocron client subtask
of [#788](https://github.com/Rekin226/aquascope/issues/788). It reads Version D
river reaches and prior lakes directly from NASA PO.DAAC, without an Earthdata
login or API key. River/lake cards, stage comparison and the evidence ladder
remain separate work.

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
