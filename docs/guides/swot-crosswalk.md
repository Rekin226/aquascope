# A screened GEOGLOWS-to-SWORD crosswalk for New Zealand

The Archive build for [#788](https://github.com/Rekin226/aquascope/issues/788)
extends the [one-VPU experiment](https://github.com/Rekin226/aquascope/blob/main/benchmarks/swot_crosswalk.md)
with reproducible files and a package lookup. It covers **GEOGLOWS v2 VPU 514**
and **SWORD v17b region 57**, not the global network or lakes/reservoirs.

The build assigns a screened candidate to 1,078 of 15,691 GEOGLOWS segments
(6.87%); for stream order 5 and above, 623 of 1,315 (47.38%). These are
coverage rates, not accuracy estimates. Fourteen segments have ambiguous
candidates and receive no SWORD ID. No match has been labelled human-verified.

## Files and provenance

The manual **Build NZ SWOT reach crosswalk** workflow writes:

```text
swot/geoglows-v2-sword-v17b/vpu=514/
  crosswalk.csv.gz
  candidates.csv.gz
  manifest.json
```

`crosswalk.csv.gz` contains every input GEOGLOWS `river_id`, stream order,
upstream area in km², screening `status`, and a `sword_id` only for an
unambiguous match. `candidates.csv.gz` retains every nearby ordinary SWORD
river, its name and drainage area, the area ratio, five-point geometry
coverage, mean distance, and both screening decisions. Geometry is not
republished. The manifest records source versions and SHA256 hashes, method
thresholds, the two coverage denominators, station spot checks, output hashes,
attribution and licences.

The published mean distances are rounded to the nearest millimetre to avoid
platform-dependent floating-point tails in the files and their hashes. Matching
and ambiguity checks use the original distances before this reporting step;
the benchmark's raw CSV output retains full precision. The manifest uses UTF-8
with LF line endings on every platform.

The workflow defaults to **build only** and keeps a review artifact. An
explicit publish run uses the Archive's existing `HF_TOKEN` and uploader,
writing only these three files under the versioned prefix. It leaves the
station catalogues and observations untouched. No production publication is
implied by adding this workflow: a maintainer must run it with publishing
enabled before the default lookup URL is available.

Inputs are versioned rather than refreshed on a weekly schedule. The build
downloads the 116 MB GEOGLOWS VPU file and reads just the roughly 3 MB SWORD
region through byte ranges in the global ZIP; it never deliberately downloads
the 2.1 GB ZIP. A source checksum mismatch stops the build. Updating either
dataset requires a reviewed source/version change and a new matching report.

## Reproduce and query

```shell
python -m pip install ".[archive,basins]" "fsspec[http]"
python -m aquascope.archive.swot_crosswalk download --inputs build/swot-inputs
python -m aquascope.archive.swot_crosswalk build --inputs build/swot-inputs --out build
```

Both commands also run locally. Existing source files are reused only after
their hashes pass. The original `python -m benchmarks.swot_crosswalk` command
continues to work and uses the same matching implementation. The CI workflow
pins the geographic build dependencies used for the reference run.

Transient HTTP 429/502/503/504, connection and timeout failures reopen the
Range ZIP at most twice, waiting 2 then 4 seconds (or a longer numeric `Retry-After`
up to 60 seconds). Verified files are kept, including the GEOGLOWS download.
Permanent HTTP errors, unsupported ranges and checksum mismatches fail immediately.

Once published, the public reader needs no geographic libraries:

```python
from aquascope.archive.swot_crosswalk import lookup_swot_reach

match = lookup_swot_reach(570053653)
assert match["status"] == "matched"
assert match["sword_id"] == "57203000041"
print(match["candidates"], match["method"], match["sources"])
```

`base_url=` can point at a served local build or another dataset's `resolve`
URL. The reader verifies file hashes and returns plain JSON-compatible data.
It reads two small compressed CSVs per call; the HTTP client's manifest cache
does not cache these binary reads. Callers making many queries can retain the
returned results for their session.

`ambiguous`, `no_nearby_river`, `geometry_failed`, `area_missing` and
`area_failed` all return `sword_id=None` and preserve the available candidate
evidence. `outside_coverage` means the GEOGLOWS ID is absent from this VPU's
table. None of these statuses means SWOT has no observations. Archive/network
errors propagate separately, and the reader never calls Hydrocron itself.

## What a match means

The engine projects both networks to EPSG:2193, considers ordinary SWORD
rivers within 500 m, and requires at least four of five points along the
GEOGLOWS segment to fall within that distance. The ratio of upstream drainage
areas must be between 0.5 and 2, inclusive. It chooses the lowest mean distance
only when the next eligible candidate is more than 100 m worse. Multiple
GEOGLOWS segments may refer to one longer SWORD reach.

These thresholds were screened on this VPU. Tightening the area factor from
2 to 1.5 produced 1,011 assignments in the experiment; widening it to 3
produced 1,134. At Wairau, SWORD's reported area was 31% below the gauge's
despite passing the screen. The benchmark details these limits and the
independent station coordinates. A candidate is not ground truth or a claim
that SWOT has usable observations for a requested time window.

SWORD IDs and geometry are version-sensitive. This crosswalk's v17b IDs are
for Hydrocron collection `SWOT_L2_HR_RiverSP_D`; do not silently apply them to
other releases. See the [Hydrocron SWORD version mapping](https://podaac.github.io/hydrocron/user-guide/sword-versions/).
River-card integration, stage-only comparison, lake/reservoir mapping and the
evidence ladder remain separate work.

## Data licence and attribution

The derived mapping is distributed under **CC BY-SA 4.0**, separately from
AquaScope's software licence. It combines TDX-Hydro by the US National
Geospatial-Intelligence Agency, modified by GEOGLOWS (CC BY-SA 4.0), with
Altenau et al.'s SWOT River Database (SWORD), v17b (CC BY 4.0). The adaptation
is the projection, distance/area screening and candidate assignment described
above; the source geometries are not included. Retain both source credits,
version references and these changes when reusing or redistributing it.

- [TDX-Hydro terms](https://earth-info.nga.mil/php/download.php?file=tdx-hydro-license)
- [GEOGLOWS distributor's per-dataset licences](https://geoglows-v2.s3.us-west-2.amazonaws.com/licenses.md)
- [GEOGLOWS hydrography and fields](https://training.geoglows.org/rfs/datasets/hydrography/)
- [SWORD v17b source, DOI and licence](https://doi.org/10.5281/zenodo.15299138)
- [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
