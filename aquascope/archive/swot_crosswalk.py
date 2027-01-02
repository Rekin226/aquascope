"""Build and read the screened NZ GEOGLOWS-to-SWORD crosswalk (#788).

Only VPU 514 and SWORD v17b region 57 have been evaluated. A candidate match is
not ground truth, nor evidence that SWOT observations exist. Geographic build
dependencies stay lazy so the published CSVs can also be read in the browser.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import hashlib
import io
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from aquascope.archive.publish import DEFAULT_REPO_ID
from aquascope.utils.http_client import MAX_RETRY_AFTER_SECONDS, CachedHTTPClient

if TYPE_CHECKING:
    import geopandas as gpd
    import numpy as np
    import pandas as pd

logger = logging.getLogger(__name__)

NZTM = "EPSG:2193"
RADIUS_M = 500
AREA_FACTOR = 2
TIE_M = 100
ARCHIVE_PATH = "swot/geoglows-v2-sword-v17b/vpu=514"
STREAMS_URL = "https://geoglows-v2.s3.us-west-2.amazonaws.com/hydrography/vpu=514/streams_514.gpkg"
SWORD_URL = "https://zenodo.org/records/15299138/files/SWORD_v17b_shp.zip"
SWORD_LAYER = "oc_sword_reaches_hb57_v17b"
INPUT_SHA256 = {
    "streams_514.gpkg": "7ff9a8269d991fa1a66fdf0a8cbb49e880a9a2d60a64c32416a6d8a368a468a8",
    f"{SWORD_LAYER}.shp": "2c2de197e8ff5340c9048b497b23d25df48b5d00b5d7b71daf20ec60b4f56981",
    f"{SWORD_LAYER}.shx": "f694a26aa452f5033e217b25534045b512507e19ef965be817474cee9564476d",
    f"{SWORD_LAYER}.dbf": "c7c751ec4d603ffb60e351bf510e720d00f2d3d320aa16266ecbe1aecd4e6a32",
    f"{SWORD_LAYER}.prj": "a02a27b1d1982c8516d83398e85a3c8b1aef1713c13ef4d84d7bde17430c07c4",
    f"{SWORD_LAYER}.cpg": "09fc313075748ce8ead962229ed89c919d5a9ff71974ee725a0b48bb87d975a2",
}
CAVEAT = (
    "Screened candidates, not ground truth or human-verified matches. New Zealand VPU 514 only. "
    "A match does not establish SWOT observation availability or quality. No lake/reservoir mapping."
)
METHOD = {"crs": NZTM, "radius_m": RADIUS_M, "sample_fractions": [0.1, 0.3, 0.5, 0.7, 0.9],
          "minimum_near_points": 4, "area_ratio": [1 / AREA_FACTOR, AREA_FACTOR], "ambiguity_gap_m": TIE_M,
          "sword_type": 1}
SOURCES = {
    "geoglows": {"version": "v2", "vpu": "514", "url": STREAMS_URL, "licence": "CC-BY-SA-4.0",
                 "attribution": "TDX-Hydro (US National Geospatial-Intelligence Agency), modified by GEOGLOWS",
                 "terms": "https://geoglows-v2.s3.us-west-2.amazonaws.com/licenses.md",
                 "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/"},
    "sword": {"version": "v17b", "region": "57", "url": SWORD_URL, "licence": "CC-BY-4.0",
              "compatible_collection": "SWOT_L2_HR_RiverSP_D",
              "attribution": "Altenau et al., SWOT River Database (SWORD), v17b",
              "publication": "https://doi.org/10.1029/2021WR030054",
              "licence_url": "https://creativecommons.org/licenses/by/4.0/",
              "terms": "https://doi.org/10.5281/zenodo.15299138"},
}
# Independent station coordinates and catchment areas, sourced in the benchmark notes.
SITES = {
    "Buller at Te Kuha (93203)": (-41.8342457, 171.6993625, 6350),
    "Grey at Dobson (91401)": (-42.4532880, 171.2978045, 3830),
    "Wairau at Tuamarina (5870110)": (-41.44, 173.96, 3430),
}


def _sample(lines: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """Sample across the total length, including every part of a multipart channel."""
    import numpy as np
    import shapely

    parts, parent = shapely.get_parts(lines, return_index=True)
    lengths = shapely.length(parts)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    first = np.r_[True, np.diff(parent) != 0]
    offsets = starts[first]
    targets = offsets[:, None] + shapely.length(lines)[:, None] * fractions
    indices = np.searchsorted(ends, targets)
    points: np.ndarray = shapely.line_interpolate_point(parts[indices], targets - starts[indices])
    return points


def crosswalk(streams: gpd.GeoDataFrame, sword: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a decision per GEOGLOWS reach and the evidence for every nearby SWORD river."""
    import numpy as np
    import pandas as pd
    import shapely

    streams = streams.to_crs(NZTM).reset_index(drop=True)
    rivers = sword.loc[sword["type"] == 1].to_crs(NZTM).reset_index(drop=True)
    for frame, key in [(streams, "LINKNO"), (rivers, "reach_id")]:
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError(f"{key} must identify one reach per row")
        if not frame.geometry.geom_type.isin(["LineString", "MultiLineString"]).all() or (frame.length <= 0).any():
            raise ValueError(f"{key} has an empty or non-linear geometry")

    lines = streams.geometry.to_numpy()
    reaches = rivers.geometry.to_numpy()
    pairs = shapely.STRtree(reaches).query(lines, predicate="dwithin", distance=RADIUS_M)
    src, dst = pairs
    geog_area = streams.DSContArea.to_numpy(dtype=float) / 1e6
    sword_area = rivers.facc.to_numpy(dtype=float)[dst]
    ratio = np.full(len(src), np.nan)
    known = (np.isfinite(geog_area[src]) & (geog_area[src] > 0) & np.isfinite(sword_area) & (sword_area > 0))
    np.divide(geog_area[src], sword_area, where=known, out=ratio)
    samples = _sample(lines, np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
    dist = shapely.distance(samples[src], reaches[dst, None])

    candidates = pd.DataFrame({
        "river_id": streams.LINKNO.to_numpy()[src], "sword_id": rivers.reach_id.to_numpy()[dst],
        "river_name": rivers.river_name.to_numpy()[dst], "sword_km2": sword_area, "area_ratio": ratio,
        "near_points": np.sum(dist <= RADIUS_M, axis=1), "mean_distance_m": dist.mean(axis=1),
    }).sort_values(["river_id", "mean_distance_m", "sword_id"], ignore_index=True)
    candidates["geometry_ok"] = candidates.near_points >= 4
    candidates["area_ok"] = candidates.area_ratio.between(1 / AREA_FACTOR, AREA_FACTOR)
    eligible = candidates[candidates.geometry_ok & candidates.area_ok]
    best = eligible.drop_duplicates("river_id").set_index("river_id")
    second = eligible[eligible.groupby("river_id").cumcount() == 1].set_index("river_id")
    ambiguous = (second.mean_distance_m - best.mean_distance_m).le(TIE_M)

    links = streams[["LINKNO", "strmOrder"]].rename(columns={"LINKNO": "river_id", "strmOrder": "strahler_order"})
    links["geoglows_km2"] = geog_area
    links = links.set_index("river_id")
    links["status"] = "no_nearby_river"
    links.loc[links.index.isin(candidates.river_id), "status"] = "geometry_failed"
    near = candidates[candidates.geometry_ok]
    links.loc[links.index.isin(near.river_id), "status"] = "area_missing"
    links.loc[links.index.isin(near.loc[near.area_ratio.notna(), "river_id"]), "status"] = "area_failed"
    links.loc[best.index, "status"] = "matched"
    links.loc[ambiguous.index[ambiguous], "status"] = "ambiguous"
    links["sword_id"] = best.sword_id.reindex(links.index).astype("Int64").where(links.status == "matched")
    return links.sort_index().reset_index(), candidates


def report(streams: gpd.GeoDataFrame, sword: gpd.GeoDataFrame, links: pd.DataFrame, candidates: pd.DataFrame) -> dict:
    """Coverage denominators and two independent station checks; a match is a candidate, not ground truth."""
    import pandas as pd
    import shapely
    from pyproj import Transformer

    streams = streams.to_crs(NZTM)
    rivers = sword.loc[sword["type"] == 1].to_crs(NZTM)
    matched = links[links.status == "matched"].merge(candidates, on=["river_id", "sword_id"], validate="one_to_one")
    summary = {}
    for name, subset in [("all", links), ("strahler_5_plus", links[links.strahler_order >= 5])]:
        counts = {k: int(v) for k, v in subset.status.value_counts().items()}
        rate = 100 * counts.get("matched", 0) / len(subset) if len(subset) else None
        summary[name] = {"geoglows_reaches": len(subset), "counts": counts,
                         "match_percent": round(rate, 2) if rate is not None else None}
    transform = Transformer.from_crs("EPSG:4326", NZTM, always_xy=True)
    sites = {}
    for name, (lat, lon, area) in SITES.items():
        point = shapely.Point(*transform.transform(lon, lat))
        g = streams.loc[streams.distance(point).idxmin()]
        s = rivers.loc[rivers.distance(point).idxmin()]
        decision = links.loc[links.river_id == g.LINKNO].iloc[0]
        sites[name] = {
            "lat": lat, "lon": lon, "reported_km2": area, "river_id": int(g.LINKNO),
            "geoglows_distance_m": round(g.geometry.distance(point)), "geoglows_km2": round(g.DSContArea / 1e6, 1),
            "nearest_sword_id": int(s.reach_id), "nearest_sword_name": s.river_name,
            "sword_distance_m": round(s.geometry.distance(point)), "sword_km2": round(float(s.facc), 1),
            "status": decision.status,
            "assigned_sword_id": None if pd.isna(decision.sword_id) else int(decision.sword_id),
        }
    return {"sword_rows": len(sword), "sword_rivers": len(rivers), "coverage": summary,
            "distinct_matched_sword_rivers": int(matched.sword_id.nunique()),
            "area_ratio_quantiles": {str(p): round(float(v), 3) for p, v in matched.area_ratio.quantile(
                [0.1, 0.5, 0.9]).items()} if len(matched) else {},
            "stations": sites}


def _check_hash(data: bytes, expected: str, name: str) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name}: checksum mismatch; do not mix input or archive versions")


def _sword_retry_delay(exc: Exception, attempt: int) -> float | None:
    """Retry only transient range-HTTP failures, with the shared Retry-After cap."""
    import asyncio

    import aiohttp

    # fsspec's metadata probe wraps its failed GET, including a transient 504.
    if isinstance(exc, FileNotFoundError) and isinstance(exc.__cause__, Exception):
        exc = exc.__cause__
    wait = float(2**attempt)
    if isinstance(exc, aiohttp.ClientResponseError):
        if exc.status not in {429, 502, 503, 504}:
            return None
        value = exc.headers.get("Retry-After") if exc.headers is not None else None
        try:
            after = float(value) if value is not None else None
        except ValueError:
            after = None
        if after is not None and math.isfinite(after) and after >= 0:
            if after > MAX_RETRY_AFTER_SECONDS:
                return None
            wait = max(wait, after)
        return wait
    if isinstance(exc, aiohttp.ClientSSLError):
        return None
    if isinstance(exc, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError,
                        asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return wait
    return None


def download_inputs(folder: str | Path) -> None:
    """Read the 116 MB VPU file and only the ~3 MB SWORD region from its ZIP.

    Existing inputs must match the pinned hashes. The ZIP reader requires byte
    ranges; it does not fall back to downloading the 2.1 GB global archive.
    Transient failures reopen it at most twice, retaining verified members.
    """
    import zipfile

    import fsspec

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, expected in INPUT_SHA256.items():
        path = folder / name
        if path.exists():
            _check_hash(path.read_bytes(), expected, name)
        else:
            missing.append(name)
    if "streams_514.gpkg" in missing:
        client = CachedHTTPClient(timeout=180, retries=2)
        try:
            data = client.get_bytes(STREAMS_URL)
        finally:
            client.close()
        _check_hash(data, INPUT_SHA256["streams_514.gpkg"], "streams_514.gpkg")
        (folder / "streams_514.gpkg").write_bytes(data)
    sword_files = [name for name in missing if name.startswith(SWORD_LAYER)]
    for attempt in range(1, 4):
        if not sword_files:
            return
        try:
            with fsspec.open(SWORD_URL, "rb", block_size=131072) as remote, zipfile.ZipFile(remote) as archive:
                for name in list(sword_files):
                    data = archive.read(f"shp/OC/{name}")
                    _check_hash(data, INPUT_SHA256[name], name)
                    (folder / name).write_bytes(data)
                    sword_files.remove(name)
        except Exception as exc:  # noqa: BLE001 - fsspec wraps some aiohttp failures; classify before retrying.
            wait = _sword_retry_delay(exc, attempt) if attempt < 3 else None
            if wait is None:
                raise
            logger.warning("SWORD range read attempt %d/3 failed; reopening in %ss: %s", attempt, wait, exc)
            time.sleep(wait)


def _write_archive(out: str | Path, links: pd.DataFrame, candidates: pd.DataFrame, summary: dict) -> dict:
    folder = Path(out) / ARCHIVE_PATH
    folder.mkdir(parents=True, exist_ok=True)
    # Round only persisted evidence, after screening; keep the caller's full precision.
    candidates = candidates.assign(mean_distance_m=candidates.mean_distance_m.round(3))
    files = {}
    for name, table in [("crosswalk.csv.gz", links), ("candidates.csv.gz", candidates)]:
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0) as compressed:
            compressed.write(table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        data = buffer.getvalue()
        (folder / name).write_bytes(data)
        files[name] = {"rows": len(table), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"schema_version": 1, "scope": {"country": "New Zealand", "vpu": "514", "sword_region": "57"},
                "method": METHOD, "sources": SOURCES, "licence": "CC-BY-SA-4.0", "caveat": CAVEAT,
                "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "adaptation": "Projected source lines; calculated distance/area screens and candidate assignments. "
                              "No source geometry republished. No warranty or endorsement by source providers.",
                "input_sha256": INPUT_SHA256, "files": files, "summary": summary}
    (folder / "manifest.json").write_bytes((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return manifest


def _finite(value: str) -> float | None:
    number = float(value) if value else None
    return number if number is not None and math.isfinite(number) else None


def build_nz_crosswalk(inputs: str | Path, out: str | Path) -> dict[str, Any]:
    """Build the complete, version-pinned VPU 514 crosswalk; no partial builds."""
    import geopandas as gpd

    inputs = Path(inputs)
    for name, expected in INPUT_SHA256.items():
        _check_hash((inputs / name).read_bytes(), expected, name)
    streams = gpd.read_file(inputs / "streams_514.gpkg", engine="pyogrio",
                           columns=["LINKNO", "DSContArea", "strmOrder"])
    sword = gpd.read_file(inputs / f"{SWORD_LAYER}.shp", engine="pyogrio",
                         columns=["reach_id", "facc", "type", "river_name"])
    links, candidates = crosswalk(streams, sword)
    return _write_archive(out, links, candidates, report(streams, sword, links, candidates))


def publish_crosswalk(out: str | Path, repo_id: str = DEFAULT_REPO_ID) -> str:
    """Publish only the complete NZ crosswalk prefix, using the Archive uploader."""
    from aquascope.archive.publish import publish_folder

    folder = Path(out) / ARCHIVE_PATH
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or manifest.get("input_sha256") != INPUT_SHA256
            or manifest.get("method") != METHOD
            or manifest.get("files", {}).get("crosswalk.csv.gz", {}).get("rows") != 15691):
        raise ValueError("Only a complete, pinned VPU 514 build can be published")
    for name in ("crosswalk.csv.gz", "candidates.csv.gz"):
        _check_hash((folder / name).read_bytes(), manifest["files"][name]["sha256"], name)
    return cast(str, publish_folder(out, repo_id=repo_id, create=False,
                          allow_patterns=[f"{ARCHIVE_PATH}/{name}" for name in
                                          ("crosswalk.csv.gz", "candidates.csv.gz", "manifest.json")],
                          commit_message="Publish screened VPU 514 GEOGLOWS v2 / SWORD v17b crosswalk"))


@functools.lru_cache(maxsize=4)
def _load_crosswalk(base: str) -> tuple[dict[str, Any], tuple[dict[str, str], ...], tuple[dict[str, str], ...]]:
    """Download and parse the crosswalk tables once per base URL per process."""
    client = CachedHTTPClient(
        cache_dir=Path("data/cache/swot-crosswalk"),
        cache_ttl_seconds=86400,
        retries=1,
    )
    try:
        manifest = client.get_json(f"{base}/manifest.json")
        if manifest.get("schema_version") != 1 or manifest.get("input_sha256") != INPUT_SHA256:
            raise ValueError("Unsupported SWOT crosswalk version")
        tables = []
        for name in ("crosswalk.csv.gz", "candidates.csv.gz"):
            data = client.get_bytes(f"{base}/{name}")
            _check_hash(data, manifest["files"][name]["sha256"], name)
            tables.append(tuple(csv.DictReader(io.StringIO(gzip.decompress(data).decode("utf-8")))))
    finally:
        client.close()
    return manifest, tables[0], tables[1]


def lookup_swot_reach(
    river_id: int | str, *, base_url: str = f"https://huggingface.co/datasets/{DEFAULT_REPO_ID}/resolve/main",
    client: CachedHTTPClient | None = None,
) -> dict[str, Any]:
    """Look up a GEOGLOWS reach in the screened NZ crosswalk, preserving evidence.

    ``sword_id`` is a string only for an unambiguous screened match, otherwise
    None. ``outside_coverage`` means no row in this VPU, not no SWOT coverage.
    Read/download failures propagate; they must not be interpreted as no match.
    No Hydrocron request is made. The caller decides whether to use a candidate.
    """
    if (isinstance(river_id, bool) or not isinstance(river_id, (int, str))
            or not re.fullmatch(r"[1-9]\d{8}", str(river_id))):
        raise ValueError("Expected a nine-digit GEOGLOWS river ID, not a SWORD reach ID")
    river_id = str(river_id)
    base = f"{base_url.rstrip('/')}/{ARCHIVE_PATH}"
    if client is None:
        manifest, crosswalk_rows, candidate_rows = _load_crosswalk(base)
    else:
        manifest = client.get_json(f"{base}/manifest.json")
        if manifest.get("schema_version") != 1 or manifest.get("input_sha256") != INPUT_SHA256:
            raise ValueError("Unsupported SWOT crosswalk version")
        tables = []
        for name in ("crosswalk.csv.gz", "candidates.csv.gz"):
            data = client.get_bytes(f"{base}/{name}")
            _check_hash(data, manifest["files"][name]["sha256"], name)
            tables.append(list(csv.DictReader(io.StringIO(gzip.decompress(data).decode("utf-8")))))
        crosswalk_rows, candidate_rows = tables
    row = next((r for r in crosswalk_rows if r["river_id"] == river_id), None)
    evidence = []
    for r in candidate_rows:
        if r["river_id"] == river_id:
            evidence.append({"sword_id": r["sword_id"], "river_name": r["river_name"],
                             "sword_km2": _finite(r["sword_km2"]), "area_ratio": _finite(r["area_ratio"]),
                             "near_points": int(r["near_points"]), "mean_distance_m": float(r["mean_distance_m"]),
                             "geometry_ok": r["geometry_ok"] == "True", "area_ok": r["area_ok"] == "True"})
    return {"river_id": river_id, "status": row["status"] if row else "outside_coverage",
            "sword_id": row["sword_id"] if row and row["status"] == "matched" else None,
            "geoglows_km2": _finite(row["geoglows_km2"]) if row else None,
            "candidates": evidence, "scope": manifest["scope"], "method": manifest["method"],
            "sources": manifest["sources"], "licence": manifest["licence"],
            "caveat": manifest["caveat"], "manifest_url": f"{base}/manifest.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "build", "publish", "lookup"])
    parser.add_argument("--inputs", type=Path, default=Path("build/swot-inputs"))
    parser.add_argument("--out", type=Path, default=Path("build"))
    parser.add_argument("--repo", default=DEFAULT_REPO_ID)
    parser.add_argument("--river-id")
    args = parser.parse_args()
    if args.command == "download":
        download_inputs(args.inputs)
    elif args.command == "build":
        print(json.dumps(build_nz_crosswalk(args.inputs, args.out), indent=2))
    elif args.command == "publish":
        print(publish_crosswalk(args.out, args.repo))
    else:
        base = f"https://huggingface.co/datasets/{args.repo}/resolve/main"
        print(json.dumps(lookup_swot_reach(args.river_id, base_url=base), indent=2))


if __name__ == "__main__":
    main()
