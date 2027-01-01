"""aquascope.bulletin_year: the observed year, the annual state of the rivers (#895), on synthetic records."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from aquascope import bulletin
from aquascope import bulletin_year as by

# ── synthetic records ───────────────────────────────────────────────────────


def years_of(source: str, sid: str, start: int, end: int, level: dict[int, float] | float, *,
             drop: dict[int, int] | None = None, low: tuple[int, str, int, float] | None = None) -> pd.DataFrame:
    """Daily rows from ``start`` to ``end`` at ``level`` (per year or flat). ``drop`` removes the last N days of a
    year; ``low`` = (year, first day, days, value) writes a low-flow spell; a peak of 5x the level sits on 1 March."""
    rows = []
    for y in range(start, end + 1):
        v = level[y] if isinstance(level, dict) else level
        idx = pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
        if drop and y in drop:
            idx = idx[: len(idx) - drop[y]]
        vals = np.full(len(idx), float(v))
        vals[(idx.month == 3) & (idx.day == 1)] = 5.0 * v
        if low and low[0] == y:
            first = pd.Timestamp(low[1])
            mask = (idx >= first) & (idx < first + pd.Timedelta(days=low[2]))
            vals[mask] = low[3]
        rows.append(pd.DataFrame({"source": source, "station_id": sid, "date": idx, "value": vals}))
    return pd.concat(rows, ignore_index=True)


CATALOG = [
    {"source": "usgs", "station_id": "U1", "name": "BIG RIVER AT TOWN", "country": "USA", "latitude": 40.0,
     "longitude": -75.0},
    {"source": "usgs", "station_id": "U2", "name": "SMALL CREEK", "country": "USA", "latitude": 41.0,
     "longitude": -74.0},
    {"source": "uk_ea", "station_id": "E1", "name": "Kingston", "river": "River Thames", "country": "GBR",
     "latitude": 51.4, "longitude": -0.3},
]


# ── years and the numbers ───────────────────────────────────────────────────


def test_a_year_is_read_from_text_and_defaults_to_the_last_full_one():
    assert by.parse_year("2026") == 2026 and by.parse_year(2025) == 2025
    assert by.parse_year(None, today=date(2027, 1, 6)) == 2026
    for bad in ("26", "2026-01", "year"):
        with pytest.raises(ValueError, match="not a year"):
            by.parse_year(bad)


def test_annual_means_count_days_once_and_per_calendar_year():
    df = years_of("usgs", "U1", 2000, 2001, {2000: 1.0, 2001: 2.0}, drop={2001: 65})
    dup = df[df["date"] == pd.Timestamp("2000-06-01")].assign(value=1.0)
    m = by.annual_means(pd.concat([df, dup]))
    assert list(m.columns) == ["source", "station_id", "year", "mean", "n_days"]
    assert m["n_days"].tolist() == [366, 300]       # 2000 is a leap year; the duplicate day counts once
    assert m["mean"].round(4).tolist() == [round((365 + 5) / 366, 4), round((299 * 2 + 10) / 300, 4)]
    assert by.annual_means(None).empty


def test_the_longest_run_below_needs_consecutive_days_and_keeps_the_first_of_equal_runs():
    d = pd.date_range("2026-01-01", periods=10, freq="D")
    v = [5, 1, 1, 5, 1, 1, 5, 1, 1, 1]
    assert by.longest_run_below(d, v, 2.0) == {"days": 3, "start": "2026-01-08", "end": "2026-01-10"}
    assert by.longest_run_below(d[:6], v[:6], 2.0)["start"] == "2026-01-02"     # two runs of 2: the first
    gap = d.delete(2)                                                          # a missing day ends a run
    assert by.longest_run_below(gap, [1] * 9, 2.0) == {"days": 7, "start": "2026-01-04", "end": "2026-01-10"}
    assert by.longest_run_below(d, v, None)["days"] == 0
    assert by.longest_run_below(d, [5] * 10, 2.0) == {"days": 0, "start": None, "end": None}


def test_gauge_facts_give_the_peak_day_and_the_spell_below_the_threshold():
    df = years_of("usgs", "U1", 2026, 2026, 10.0, low=(2026, "2026-08-01", 40, 0.5))
    f = by.gauge_facts(df, {("usgs", "U1"): 2.0})[("usgs", "U1")]
    assert f["peak_date"] == "2026-03-01" and f["peak_value"] == 50.0
    assert (f["spell_days"], f["spell_start"], f["spell_end"]) == (40, "2026-08-01", "2026-09-09")
    no_thr = by.gauge_facts(df)[("usgs", "U1")]
    assert no_thr["spell_days"] == 0 and no_thr["low_flow_threshold"] is None


# ── the bulletin ────────────────────────────────────────────────────────────


def _hist(target: float, base: float = 10.0) -> dict[int, float]:
    h = {y: base + (y - 2010) for y in range(2010, 2026)}    # 10 .. 25
    h[2026] = target
    return h


def _sample() -> dict:
    means = pd.concat([
        by.annual_means(years_of("usgs", "U1", 2010, 2026, _hist(60.0, base=30.0))),      # a record high
        by.annual_means(years_of("usgs", "U2", 2010, 2026, _hist(18.0))),                 # normal
        by.annual_means(years_of("uk_ea", "E1", 2010, 2026, _hist(2.0, base=20.0))),      # a record low
        by.annual_means(years_of("uk_ea", "E2", 2010, 2026, _hist(15.0), drop={2026: 60})),   # 305 days: out
        by.annual_means(years_of("uk_ea", "E3", 2022, 2026, 4.0)),                         # short record
    ])
    facts = {("uk_ea", "E1"): {"peak_date": "2026-03-01", "peak_value": 10.0, "low_flow_threshold": 3.0,
                               "spell_days": 120, "spell_start": "2026-06-01", "spell_end": "2026-09-28"},
             ("usgs", "U1"): {"peak_date": "2026-03-01", "peak_value": 300.0, "low_flow_threshold": 20.0,
                              "spell_days": 0, "spell_start": None, "spell_end": None}}
    return by.compute_annual(means, 2026, facts=facts, catalog=CATALOG, considered=[("usgs", "U9")],
                             left_out_sources={"greece_openhi": 6}, made="2027-01-06T09:00:00Z")


def test_the_annual_bulletin_classes_counts_and_says_why_gauges_are_out():
    b = _sample()
    assert b["period"] == "year" and b["year"] == b["key"] == "2026" and b["title"] == "The observed year"
    cov = b["coverage"]
    assert cov["considered"] == 6 and cov["classed"] == 3
    assert cov["excluded"] == {"no_days": 1, "few_days": 1, "short_record": 1}
    g = {r["station_id"]: r for r in b["gauges"]}
    assert g["U1"]["record"] == "high" and g["E1"]["record"] == "low" and g["U2"]["class"] == "normal"
    assert g["E1"]["spell_days"] == 120 and g["U1"]["peak_value"] == 300.0 and g["U2"]["peak_date"] is None
    assert b["notable"]["longest_low_flow"][0]["station_id"] == "E1"
    assert {c["country"] for c in b["countries"]} == {"USA", "GBR"}


def test_the_summary_and_coverage_line_never_call_the_shares_global():
    b = _sample()
    s = b["summary"]
    assert s.startswith("In 2026, 3 gauges in 2 countries had at least 330 days of flow")
    assert "1 gauge had its lowest year on record and 1 gauge its highest." in s
    assert "The longest low-flow spell among sizeable rivers was 120 days, at Kingston (United Kingdom)" in s
    line = b["coverage"]["line"]
    assert "the United States (67 %)" in line and "the United Kingdom (33 %)" in line
    assert "not global" in line and "global share" not in s
    assert b["headline"] == "2026: 33 % of 3 gauges below normal, 33 % normal, 33 % above."


def test_equal_country_medians_do_not_name_one_country_as_both_driest_and_wettest():
    size = bulletin.MIN_COUNTRY_GAUGES
    codes = ["USA"] * size + ["GBR"] * size
    means = pd.DataFrame([("test", str(i), year, 10.0, 365)
                          for i in range(len(codes)) for year in range(2015, 2026)],
                         columns=["source", "station_id", "year", "mean", "n_days"])
    cat = [{"source": "test", "station_id": str(i), "country": code} for i, code in enumerate(codes)]
    summary = by.compute_annual(means, 2025, catalog=cat)["summary"]
    assert "driest" not in summary and "wettest" not in summary

    means.loc[(means.year == 2025) & (means.station_id.astype(int) < size), "mean"] = 1.0
    summary = by.compute_annual(means, 2025, catalog=cat)["summary"]
    assert "driest" in summary and "wettest" in summary


def test_missing_country_metadata_does_not_locate_all_gauges_in_the_one_known_country():
    means = pd.DataFrame([("usgs", sid, year, 10.0, 365)
                          for sid in ("U1", "U2", "U3") for year in range(2015, 2026)],
                         columns=["source", "station_id", "year", "mean", "n_days"])
    cat = [{"source": "usgs", "station_id": "U1", "country": "USA"}]
    b = by.compute_annual(means, 2025, catalog=cat)
    assert b["summary"].startswith("In 2025, 3 gauges had at least")
    line = b["coverage"]["line"]
    assert "the United States (33 %)" in line and "most of them" not in line
    assert "2 gauges" in line and "unknown" in line
    assert "unknown for every" in by.compute_annual(means, 2025)["coverage"]["line"]


def test_the_wmo_side_by_side_uses_the_report_numbers_and_names_both_methods():
    b = _sample()
    assert [(r["class"], r["observed"], r["wmo"]) for r in b["wmo"]["rows"]] == [
        ("below", 33, 36), ("normal", 33, 36), ("above", 33, 21)]
    assert by.WMO_REFERENCE["year"] == 2025 and by.WMO_REFERENCE["no_data"] == 7
    md = by.render_annual(b, "md")
    assert "Next to WMO's statement" in md and "WMO has not published 2026 yet" in md
    assert "% of basin area" in md and "% of gauges" in md and "WMO-No. 1402" in md


def test_the_document_renders_to_html_and_markdown():
    b = _sample()
    html = by.render_annual(b, "html")
    assert "Annual bulletin" in html and "The observed year" in html and "Lowest year on record" in html
    assert "DRAFT" not in html
    md = by.render_annual(b, "md")
    assert "| Gauge | Country | Days | From | To | Below (m³/s) |" in md
    assert "2026-06-01" in md and "Greece OpenHi.net" in md
    assert "\u2014" not in html and "\u2014" not in md
    empty = by.compute_annual(pd.DataFrame(columns=["source", "station_id", "year", "mean", "n_days"]), 2026)
    assert "classes none" in empty["summary"] and "Next to WMO" not in by.render_annual(empty, "md")


def test_write_annual_writes_the_year_folder(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")
    import pyarrow.parquet as pq

    from aquascope import river_path

    monkeypatch.setattr(river_path, "_countries", lambda: [])
    b = _sample()
    by.write_annual(b, tmp_path)
    folder = tmp_path / "bulletins" / "2026"
    for name in ("bulletin.html", "bulletin.md", "bulletin.json", "status.parquet"):
        assert (folder / name).exists(), name
    t = pq.read_table(folder / "status.parquet")
    assert t.column_names == by.STATUS_COLUMNS and t.num_rows == 3
    assert set(t.column("year").to_pylist()) == {"2026"}
    assert json.loads((folder / "bulletin.json").read_text(encoding="utf-8"))["year"] == "2026"


def test_the_index_keeps_the_months_and_the_years_apart():
    b = _sample()
    months = {"latest": "2026-12", "months": [{"month": "2026-12"}], "folder": "bulletins"}
    idx = by.update_index_year(months, b)
    assert idx["latest"] == "2026-12" and idx["months"] == [{"month": "2026-12"}]     # the Explorer's view is kept
    assert idx["latest_year"] == "2026" and idx["years"][0]["classed"] == 3
    idx = by.update_index_year({**idx, "years": [{"year": "2025"}, {"year": "2026", "old": True}]}, b)
    assert [e["year"] for e in idx["years"]] == ["2026", "2025"] and "old" not in idx["years"][0]
    # and a later monthly run keeps the years
    m = bulletin.compute_bulletin(pd.DataFrame(columns=["source", "station_id", "year", "mean", "n_days"]),
                                  "2027-01", made="2027-02-03T07:00:00Z")
    after = bulletin.update_index(idx, m)
    assert after["latest"] == "2027-01" and after["latest_year"] == "2026" and len(after["years"]) == 2


# ── building from an Archive copy ───────────────────────────────────────────


def _bundle(path, rows: pd.DataFrame) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.table({"station_id": rows["station_id"].astype(str).tolist(),
                  "date": pa.array([d.date() for d in rows["date"]], type=pa.date32()),
                  "value": rows["value"].astype(float).tolist()})
    pq.write_table(t, path)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    hist = {y: 10.0 + (y - 2012) for y in range(2012, 2026)}      # 10 .. 23
    a = pd.concat([
        years_of("usgs", "U1", 2012, 2026, {**hist, 2026: 12.0}, low=(2026, "2026-07-01", 50, 0.1)),  # dry summer
        years_of("usgs", "U2", 2012, 2026, {**hist, 2026: 15.0}, drop={2026: 50}),                   # 315 days
        years_of("usgs", "U3", 2021, 2026, 5.0),                                                     # short
    ])
    _bundle(tmp_path / "obs" / "discharge" / "usgs.parquet", a)
    g = years_of("greece_openhi", "G1", 2012, 2026, 3.0)
    _bundle(tmp_path / "obs" / "discharge" / "greece_openhi.parquet", g)
    monkeypatch.setattr(bulletin, "_catalog_rows", lambda root: [
        {"source": "usgs", "station_id": "U1", "name": "ONE", "country": "USA", "latitude": 40.0, "longitude": -75.0},
    ])
    monkeypatch.setattr(bulletin, "_basin_ids", lambda root: ({}, {}))
    return tmp_path


@pytest.mark.parametrize(("p10", "flow", "expected"), [(1.123456, 1.123456, 0), (1.12344, 1.12342, 365)])
def test_low_flow_spells_compare_unrounded_daily_values_and_thresholds(tmp_path, p10, flow, expected):
    pytest.importorskip("pyarrow")
    # A constant history gives a known p10. Rounding it up invents a spell at
    # equality, and rounding it down can hide a genuine spell just below p10.
    days = pd.date_range("2015-01-01", "2025-12-31")
    rows = pd.DataFrame({"station_id": "U1", "date": days, "value": np.where(days.year == 2025, flow, p10)})
    path = tmp_path / "usgs.parquet"
    _bundle(path, rows)
    _, daily, thresholds, _ = by.read_year(path, "usgs", 2025)
    facts = by.gauge_facts(daily, thresholds)[("usgs", "U1")]
    assert facts["spell_days"] == expected


def test_read_year_aggregates_with_arrow_and_takes_the_threshold_from_other_years(archive):
    means, this, thr, last = by.read_year(archive / "obs" / "discharge" / "usgs.parquet", "usgs", 2026)
    u1 = means[means["station_id"] == "U1"].set_index("year")
    assert u1.loc[2026, "n_days"] == 365 and u1.loc[2024, "n_days"] == 366
    assert set(this["station_id"]) == {"U1", "U2", "U3"} and (this["date"].dt.year == 2026).all()
    # U1's 2026 spell (0.1) is not in its threshold: the 10th percentile of its other years is about 11
    assert 10.0 <= thr[("usgs", "U1")] <= 13.0
    assert dict(zip(last["station_id"], last["last"].dt.date))["U2"] == date(2026, 11, 11)


def test_build_annual_reads_the_bundles_and_leaves_share_alike_sources_out(archive):
    b = by.build_annual(2026, archive=archive, today=date(2027, 1, 6))
    cov = b["coverage"]
    assert b["origin"] == "built" and not b["smoke"]
    assert cov["considered"] == 3 and cov["classed"] == 1
    assert cov["excluded"]["few_days"] == 1 and cov["excluded"]["short_record"] == 1
    assert cov["left_out_sources"] == {"greece_openhi": 1}
    u1 = b["gauges"][0]
    assert u1["record"] is None and u1["class"] == "much_below" and u1["name"] == "ONE"
    assert (u1["spell_days"], u1["spell_start"]) == (50, "2026-07-01") and u1["peak_date"] == "2026-03-01"
    with pytest.raises(ValueError, match="not over yet"):
        by.build_annual(2026, archive=archive, today=date(2026, 12, 31))


def test_build_year_writes_publishes_the_year_folder_and_a_smoke_run_never_publishes(archive, tmp_path,
                                                                                     monkeypatch):
    from aquascope import river_path
    from aquascope.archive import health_jobs
    from aquascope.archive import publish as pub

    monkeypatch.setattr(river_path, "_countries", lambda: [])
    monkeypatch.setattr(bulletin, "_today", lambda: date(2027, 1, 6))
    (archive / "bulletins").mkdir()
    (archive / "bulletins" / "index.json").write_text(json.dumps({"latest": "2026-12", "months": [
        {"month": "2026-12"}]}), encoding="utf-8")
    out = tmp_path / "out"
    assert bulletin.main(["build", "--archive", str(archive), "--out", str(out), "--year", "2026", "--smoke"]) == 0
    with pytest.raises(RuntimeError, match="smoke"):
        bulletin.publish(out)
    calls = []

    def fake_publish(folder, repo_id, **kw):
        calls.append(sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()))
        return "https://huggingface.co/commit/y"

    monkeypatch.setattr(pub, "publish_folder", fake_publish)
    assert bulletin.main(["build", "--archive", str(archive), "--out", str(out), "--year", "2026"]) == 0
    idx = json.loads((out / "bulletins" / "index.json").read_text(encoding="utf-8"))
    assert idx["latest"] == "2026-12" and idx["latest_year"] == "2026"
    assert bulletin.publish(out, token="t") == "https://huggingface.co/commit/y"
    files = calls[0]
    assert "bulletins/2026/bulletin.html" in files and "bulletins/2026/status.parquet" in files
    assert "bulletins/index.json" in files and not any(f.startswith("bulletins/2026-") for f in files)
    assert health_jobs._bulletin(out)["data_date"] == "2026"
    with pytest.raises(SystemExit):
        bulletin.main(["build", "--archive", str(archive), "--out", str(out), "--year", "2026", "--month",
                       "2026-12"])


def test_the_workflow_builds_the_year_in_january_from_a_dispatch_input():
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "bulletin.yml"
    wf = yaml.safe_load(path.read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    crons = [s["cron"] for s in on["schedule"]]
    assert any(c.split()[2] == "3" and c.split()[3] == "*" for c in crons)       # the monthly run stays
    yearly = [c for c in crons if c.split()[3] == "1"]
    assert len(yearly) == 1
    assert "year" in on["workflow_dispatch"]["inputs"]
    build = next(s for s in wf["jobs"]["bulletin"]["steps"] if s.get("name") == "Build the bulletin")
    assert "${{" not in build["run"] and "--year" in build["run"] and yearly[0] in build["env"]["ANNUAL_CRON"]
