"""Screen GEOGLOWS VPU 514 (New Zealand) against SWORD v17b river reaches, offline.

Run `python -m benchmarks.swot_crosswalk --help` from the checkout.
The report and source downloads are in benchmarks/swot_crosswalk.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd

from aquascope.archive.swot_crosswalk import NZTM as NZTM
from aquascope.archive.swot_crosswalk import crosswalk, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", required=True, type=Path, help="GEOGLOWS streams_514.gpkg")
    parser.add_argument("--sword", required=True, type=Path, help="SWORD oc_sword_reaches_hb57_v17b.shp")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    args = parser.parse_args()
    streams = gpd.read_file(args.streams, engine="pyogrio", columns=["LINKNO", "DSContArea", "strmOrder"])
    sword = gpd.read_file(args.sword, engine="pyogrio", columns=["reach_id", "facc", "type", "river_name"])
    links, candidates = crosswalk(streams, sword)
    args.out.mkdir(parents=True, exist_ok=True)
    links.to_csv(args.out / "crosswalk.csv", index=False)
    candidates.to_csv(args.out / "candidates.csv", index=False)
    summary = report(streams, sword, links, candidates)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
