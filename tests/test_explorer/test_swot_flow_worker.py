"""Execute the worker's exact Python blocks, including record ownership and crosswalk checks."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from aquascope import rivers
from aquascope.archive import swot_crosswalk

WORKER = (Path(__file__).resolve().parents[2] / "explorer/worker.js").read_text(encoding="utf-8")
RID, SWORD = "570053653", "57203000041"


@pytest.fixture
def worker(monkeypatch):
    ns = {}
    fake = types.ModuleType("js")
    monkeypatch.setitem(sys.modules, "js", fake)
    monkeypatch.setattr(
        swot_crosswalk,
        "lookup_swot_reach",
        lambda rid: {
            "river_id": rid,
            "status": "matched",
            "sword_id": SWORD,
            "manifest_url": "fixture://crosswalk",
        },
    )

    def run(name, args):
        pattern = rf"async function {name}\(.*?const code = (?:\(k\) => )?`(.*?)`;"
        code = re.search(pattern, WORKER, re.S).group(1)
        fake.__aqCall = lambda key, slot: json.dumps(args)
        payload = json.dumps(json.dumps(args))
        code = code.replace("${payload}", payload).replace("${k}", '"key"')
        lines = code.strip().splitlines()
        exec("\n".join(lines[:-1]), ns)  # noqa: S102
        return json.loads(eval(lines[-1], ns))  # noqa: S307

    def record(river_id, **kwargs):
        kwargs["store"]["series"] = pd.Series(range(20), index=pd.date_range("2024-01-01", periods=20))
        return {
            "river_id": river_id,
            "source": "GEOGLOWS v2 retrospective simulation",
            "url": "fixture://flow",
            "unit": "m3/s",
            "series": {"t": ["2024-01-01"], "v": [0]},
        }  # plotted output deliberately downsampled

    monkeypatch.setattr(rivers, "reach_record", record)
    return run, ns


def observations():
    return {
        "feature": "Reach",
        "feature_id": SWORD,
        "observations": [
            {"time": f"2024-01-{day:02d}T03:00:00Z", "wse": day * 2, "quality_flag": "0", "units": {"wse": "m"}}
            for day in range(1, 11)
        ],
    }


def test_full_same_reach_daily_record_is_used_instead_of_plot_or_gauge_store(worker):
    run, ns = worker
    run("river", {"op": "record", "args": {"river_id": RID}})
    ns["_STORE"] = {"source": "unrelated gauge", "series": pd.Series([999])}
    result = run("swotFlow", {"river_id": RID, "hydrocron": observations()})
    assert result["status"] == "ok" and result["n_pairs"] == 10
    assert result["pearson_r"] == pytest.approx(1)
    assert result["flow_source"] == "GEOGLOWS v2 retrospective simulation" and result["modelled"]
    assert result["flow_record_window"] == {"start": "2024-01-01", "end": "2024-01-20"}
    assert result["crosswalk"]["manifest_url"] == "fixture://crosswalk"
    assert run("swotFlow", {"river_id": "570072056", "hydrocron": observations()}) == {"status": "record_not_loaded"}


@pytest.mark.parametrize("changes", [{"feature": "PriorLake"}, {"feature_id": "63470800171"}])
def test_lake_flags_and_another_sword_reach_cannot_be_mixed(worker, changes):
    run, _ = worker
    run("river", {"op": "record", "args": {"river_id": RID}})
    with pytest.raises(ValueError, match="do not match"):
        run("swotFlow", {"river_id": RID, "hydrocron": {**observations(), **changes}})


def test_model_record_cache_is_bounded(worker):
    run, ns = worker
    for rid in range(570053650, 570053655):
        run("river", {"op": "record", "args": {"river_id": str(rid)}})
    assert len(ns["_RIVER_RECORDS"]) == 4 and "570053650" not in ns["_RIVER_RECORDS"]


def test_model_unit_is_checked_instead_of_relabelled(worker):
    run, ns = worker
    run("river", {"op": "record", "args": {"river_id": RID}})
    ns["_RIVER_RECORDS"][RID]["unit"] = "cfs"
    with pytest.raises(ValueError, match="m3/s"):
        run("swotFlow", {"river_id": RID, "hydrocron": observations()})


def test_quality_scenario_is_passed_through_and_cannot_include_bad_flags(worker):
    run, _ = worker
    run("river", {"op": "record", "args": {"river_id": RID}})
    data = observations()
    data["observations"][0]["quality_flag"] = 1
    assert run("swotFlow", {"river_id": RID, "hydrocron": data})["n_pairs"] == 9
    selected = run("swotFlow", {"river_id": RID, "hydrocron": data, "quality_flags": [0, 1]})
    assert selected["status"] == "ok" and selected["selected_quality_counts"] == {"0": 9, "1": 1}
    with pytest.raises(ValueError, match="quality_flags"):
        run("swotFlow", {"river_id": RID, "hydrocron": data, "quality_flags": [3]})
