// The River tab (#516): a click (or a gauge) snapped to its GEOGLOWS v2 river
// reach, the reach's 86 years of simulated daily flow analysed like a gauge,
// and the trace to the sea with the gauges, dams and countries on the way.
// Every number comes from aquascope.rivers in the worker; this module asks for
// it and lays it out.

import { $, actions, escapeHtml, fmt, sourceStyle, state, stationKey } from "./core.js?v=__BUILD__";
import { addTableDownload, plot } from "./charts.js?v=__BUILD__";
import { addMethodOnce } from "./methods.js?v=__BUILD__";
import { flyToPoint, setPointMarker } from "./map.js?v=__BUILD__";
import {
  clearRiverNetwork, clearRiverTrace, drawRiverDams, drawRiverTrace, lightRiverNetwork, setRiversVisible,
} from "./river-map.js?v=__BUILD__";
import {
  BORDERS_CREDIT, DAMS_CREDIT, RECORD_CREDIT, damFacts, damName, notableDams, snapLine,
} from "./river-core.js?v=__BUILD__";
import { comparisonText, makeSwotLoader } from "./river-swot.js?v=__BUILD__";
import { setCard, setTab } from "./shell.js?v=__BUILD__";
import { annualMaxPoints } from "./timeline.js?v=__BUILD__";
import { call, callLight, ensureCatalogInWorker } from "./worker-client.js?v=__BUILD__";

const loadSwot = makeSwotLoader(
  (river_id) => call("swot_reach", { river_id }),
  (feature_id, start_time, end_time) => callLight("hydrocron", { feature_id, start_time, end_time }),
);

const TARGETS = {
  pt: { panel: "panel-point", methods: "pt-methods" },
  st: { panel: "panel-station", methods: "methods" },
};
const runs = { pt: { run: 0 }, st: { run: 0 } };
// A gauge opened from the trace's own list keeps the trace on the map: it is one of the stops on that path.
let keepTrace = false;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const panel = (t) => $(TARGETS[t].panel);
const box = (t) => $(`${t}-river`);
const part = (t, cls) => box(t) && box(t).querySelector(`.${cls}`);

function skeleton(t) {
  const el = box(t);
  if (!el) return;
  el.innerHTML = `
    <p class="river-snap" role="status"></p>
    <div class="card river-record" hidden>
      <div class="card-title">
        <h3>Simulated river flow <span class="muted">GEOGLOWS v2, modelled, not a gauge</span></h3>
        <span class="card-tools river-tools"></span>
      </div>
      <div class="card-body">
        <div class="kpis river-kpis"></div>
        <div id="plot-${t}-river" class="plot"></div>
        <h4>Return periods <span class="muted river-ffa-n"></span></h4>
        <table class="ffa river-ffa"></table>
        <h4>Flow duration and the year</h4>
        <div id="plot-${t}-river-fdc" class="plot"></div>
        <div id="plot-${t}-river-regime" class="plot"></div>
        <p class="basin-foot muted river-foot"></p>
      </div>
    </div>
    <div class="card river-swot" hidden>
      <div class="card-title"><h3>SWOT water level <span class="muted">New Zealand pilot</span></h3></div>
      <div class="card-body">
        <button type="button" class="btn river-swot-btn">Load recent observations</button>
        <div class="river-swot-out"></div>
      </div>
    </div>
    <div class="card river-trace" hidden>
      <div class="card-title"><h3>To the sea</h3></div>
      <div class="card-body">
        <button type="button" class="btn river-trace-btn">Trace to the sea</button>
        <div class="river-trace-out"></div>
      </div>
    </div>`;
  part(t, "river-swot-btn").addEventListener("click", () => showSwot(t));
  part(t, "river-trace-btn").addEventListener("click", () => { traceToSea(t).catch(() => {}); });   // the tab says why
}

// Snap the place (a click, or a gauge's position) to its reach. Returns the snap promise, which the
// catchment card waits on so a hillside is not described as the river below it. A click takes the main
// channel within the tolerance; a gauge sits on its own river, so it takes the nearest line, or with
// `area` (a promise of its catchment area in km², or null) the reach whose upstream area matches it.
export function startRiver(t, lat, lon, { gauge = false, area = null } = {}) {
  const r = runs[t];
  const my = ++r.run;
  Object.assign(r, { lat, lon, gauge, snap: null, reach: null, record: null, recordFor: null, recordPromise: null });
  announceReach(t, null);
  if (!keepTrace) { clearRiverTrace(); clearRiverNetwork(); }
  keepTrace = false;
  skeleton(t);
  const head = t === "pt" ? $("pt-snap") : null;
  if (head) { head.hidden = true; head.textContent = ""; }
  setTab(panel(t), "river", { enabled: false, reason: "Finding the river…" });
  // The snap reads a few stream tiles and goes to a light worker, ahead of everything else. When the reaches
  // in reach differ in size and the gauge's area is known, the area decides; that match reads the unit's
  // routing tables with pandas, which only the main worker has, so it is asked there and only then.
  const args = { lat, lon, prefer: gauge ? "nearest" : "main" };
  const promise = callLight("river", { op: "snap", args }, { priority: 2 }).then(async (snap) => {
    if (!gauge || !snap || !snap.mixed_orders) return snap;
    const a = await Promise.resolve(area).catch(() => null);
    if (!a || !(Number(a.area) > 0) || my !== r.run) return snap;
    return call("river", { op: "snap", args: { ...args, area_km2: Number(a.area) } }).catch(() => snap);
  }).then((snap) => {
    if (my !== r.run) return snap;
    r.snap = snap;
    tellSnap(t, { ...snap, lat, lon });
    const line = snapLine(snap, { gauge });
    const p = part(t, "river-snap");
    // A point's snap is said once, under its title; the tab repeats it only when there is a choice to make.
    if (p && (!head || !snap.snapped)) p.textContent = line;
    if (head) { head.textContent = line; head.hidden = !line; }
    if (snap.snapped) {
      useReach(t, { river_id: snap.river_id, lat: snap.snap_lat, lon: snap.snap_lon });
    } else if (snap.nearest) {
      offerReach(t, snap.nearest, "Use the nearest reach", "the nearest one mapped");
    }
    // A bigger river beyond the tolerance (a braided river's water is far from its centreline): offered, not taken.
    if (snap.larger) offerReach(t, snap.larger, "Use the larger river", `the larger river (order ${snap.larger.strahler_order})`);
    setTab(panel(t), "river", { enabled: true });
    return snap;
  }).catch((err) => {
    if (my === r.run) {
      const why = `Could not read the river network (${err.message}).`;
      setTab(panel(t), "river", { enabled: false, reason: why });
      // A link with tab=river said under the title that the River tab was on its way (#591): say it is not.
      if (head && !head.hidden) head.textContent = why;
      tellSnap(t, { error: err.message, lat, lon });
    }
    return null;
  });
  return promise;
}

// The reach in use, as an event on the panel ("reachchange", detail { river_id, lat, lon } or null): Watch
// (#521) keeps a reach's id with a watched point or gauge without importing this module.
function announceReach(t, reach) {
  const el = panel(t);
  if (el) el.dispatchEvent(new CustomEvent("reachchange", { detail: reach ? { ...reach } : null }));
}

// How the snap went, as an event on the panel ("riversnap", detail: the snap with the asked lat and lon, or
// { error }): the map card (#548) says "River reach ..." or "No mapped river here" from it.
function tellSnap(t, detail) {
  const el = panel(t);
  if (el) el.dispatchEvent(new CustomEvent("riversnap", { detail }));
}

// A button after the snap sentence that switches to another reach the snap named: under a point's title
// when the sentence is there, else in the River tab.
function offerReach(t, reach, label, said) {
  const head = t === "pt" ? $("pt-snap") : null;
  const p = part(t, "river-snap");
  const where = head && !head.hidden && head.textContent ? head : p;
  if (!where) return;
  const b = document.createElement("button");
  b.type = "button";
  b.className = "btn small";
  b.textContent = label;
  b.addEventListener("click", () => {
    where.querySelectorAll("button").forEach((x) => x.remove());
    useReach(t, { river_id: reach.river_id, lat: reach.lat, lon: reach.lon, chosen: true, said });
  });
  where.append(" ", b);
}

// Take a reach the snap offered ("nearest" or "larger") from outside the panel: the map card's button (#548).
// Does what the offer's own button does, and removes those buttons. Returns the reach, or null.
export function takeOfferedReach(t, which) {
  const r = runs[t];
  const reach = r && r.snap && r.snap[which];
  if (!reach) return null;
  for (const where of [t === "pt" ? $("pt-snap") : null, part(t, "river-snap")]) {
    if (where) where.querySelectorAll("button").forEach((x) => x.remove());
  }
  const said = which === "larger" ? `the larger river (order ${reach.strahler_order})` : "the nearest one mapped";
  useReach(t, { river_id: reach.river_id, lat: reach.lat, lon: reach.lon, chosen: true, said });
  return reach;
}

function useReach(t, reach) {
  const r = runs[t];
  r.reach = reach;
  Object.assign(r, { record: null, recordFor: null, recordPromise: null });
  announceReach(t, reach);
  const swot = part(t, "river-swot");
  if (swot) {
    part(t, "river-swot-out").replaceChildren();
    part(t, "river-swot-btn").hidden = false;
    setCard(swot, "ready");
  }
  // The marker moves to the river it now stands for; the address keeps the click.
  if (t === "pt" && Number.isFinite(reach.lat) && Number.isFinite(reach.lon)) setPointMarker(reach.lat, reach.lon);
  if (reach.chosen) {
    const line = `Using river reach ${reach.river_id}, ${reach.said || "the nearest one mapped"}.`;
    const p = part(t, "river-snap");
    if (p) p.textContent = line;
    // The line under the point's title said there was no stream here; it now names the reach in use.
    const head = t === "pt" ? $("pt-snap") : null;
    if (head) { head.textContent = line; head.hidden = false; }
  }
  // On the map, at once: what drains to this reach and its way to the sea (#545). The ids come from
  // aquascope.rivers.upstream_ids and downstream_ids, which read the basin's routing tables (pandas, so
  // the main worker).
  lightRiverNetwork(reach, () => call("river", { op: "network", args: { river_id: reach.river_id, lat: reach.lat, lon: reach.lon } }));
  const trace = part(t, "river-trace");
  if (trace) { trace.hidden = false; trace.dataset.state = "ready"; }
  if (isRiverTabShown(t) || reach.chosen) loadRecord(t);
}

function isRiverTabShown(t) {
  const tab = panel(t) && panel(t).querySelector('[role="tab"][data-tab="river"]');
  return Boolean(tab && tab.getAttribute("aria-selected") === "true");
}

async function showSwot(t) {
  const r = runs[t];
  const reach = r.reach;
  const card = part(t, "river-swot");
  if (!reach || !card) return;
  const my = r.run;
  const current = () => my === r.run && r.reach === reach;
  const end = new Date();
  const start = new Date(end.getTime() - 90 * 86_400_000);
  const utc = (d) => d.toISOString().replace(/\.\d+Z$/, "Z");
  setCard(card, "loading", { message: "Checking the Archive and asking NASA Hydrocron…" });
  try {
    const data = await loadSwot(reach.river_id, utc(start), utc(end));
    if (!current()) return;
    if (data.status === "no_mapping") {
      const message = data.reason === "outside_coverage"
        ? "This reach is not in the pilot crosswalk."
        : "The pilot did not find an unambiguous SWORD match for this reach.";
      return setCard(card, "empty", { message });
    }
    if (data.status !== "ok") {
      const message = data.status === "no_observations"
        ? "The matched reach returned no observations in the past 90 days."
        : "The matched reach returned records, but none with a date, water level and quality flag.";
      return setCard(card, "empty", { message });
    }
    const out = part(t, "river-swot-out");
    out.innerHTML = `<p class="muted">NASA/CNES SWOT via Hydrocron, past 90 days.
      Screened SWORD reach ${escapeHtml(data.swordId)}. Water level, not discharge.</p>
      <p class="muted">Quality flags: 0 good, 1 suspect, 2 degraded, 3 bad (do not use).</p>
      <table class="ffa"><thead><tr><th>Date (UTC)</th><th>Water level</th><th>Quality flag (raw)</th></tr></thead>
      <tbody>${data.rows.map((row) => `<tr><td>${escapeHtml(row.time)}</td>
        <td>${escapeHtml(fmt(row.wse, 3))} ${escapeHtml(row.units.wse)}</td>
        <td>${escapeHtml(String(row.quality_flag))}</td></tr>`).join("")}</tbody></table>
      <label>Comparison quality policy <select class="river-swot-quality">
        <option value="0">Good only (0)</option>
        <option value="0,1">Good + suspect (0, 1; errors possible)</option>
        <option value="0,1,2">Good + suspect + degraded (0, 1, 2; large errors likely)</option>
      </select></label>
      <button type="button" class="btn river-swot-compare">Compare past year with simulated daily flow</button>
      <div class="river-swot-comparison" role="status"></div>`;
    const compare = out.querySelector(".river-swot-compare");
    const quality = out.querySelector(".river-swot-quality");
    const comparison = out.querySelector(".river-swot-comparison");
    compare.addEventListener("click", async () => {
      compare.disabled = true;
      quality.disabled = true;
      const quality_flags = quality.value.split(",").map(Number);
      comparison.textContent = "Loading a year of SWOT levels and the same reach's daily GEOGLOWS simulation…";
      try {
        const yearStart = new Date(end.getTime() - 365 * 86_400_000);
        const [yearData] = await Promise.all([
          loadSwot(reach.river_id, utc(yearStart), utc(end)), loadRecord(t),
        ]);
        if (!current()) return;
        if (yearData.status !== "ok") {
          comparison.textContent = "No usable SWOT river observations were returned for the past year's comparison.";
          return;
        }
        if (!r.record || String(r.record.river_id) !== String(reach.river_id)) {
          comparison.textContent = "The simulated flow record is unavailable. Try loading it again.";
          return;
        }
        const result = await call("swot_flow", { river_id: String(reach.river_id), hydrocron: yearData.hydrocron,
          quality_flags, start_time: utc(yearStart), end_time: utc(end) });
        if (!current()) return;
        if (result.status === "record_not_loaded") {
          Object.assign(r, { record: null, recordFor: null, recordPromise: null });
        }
        comparison.innerHTML = `<p>${escapeHtml(comparisonText(result))}</p>`;
        if (result.status !== "record_not_loaded") {
          comparison.innerHTML += `<p class="muted">${escapeHtml(result.flow_source)}, reach ${escapeHtml(result.river_id)};
            ${escapeHtml(result.units.flow)}. Requested window: ${escapeHtml(result.window.start.slice(0, 10))}
            to ${escapeHtml(result.window.end.slice(0, 10))}. Selected river quality flags (reach_q):
            ${escapeHtml(result.quality_flags.join(", "))}.
            ${result.selected_passes} passes, averaged within each UTC day. Missing days are not filled.</p>
            <p class="muted">Returned raw flags: ${escapeHtml(Object.entries(result.quality_counts)
              .map(([flag, count]) => `${flag}: ${count}`).join(", ") || "none")}.
            Included raw flags: ${escapeHtml(Object.entries(result.selected_quality_counts)
              .map(([flag, count]) => `${flag}: ${count}`).join(", ") || "none")}.
            Available simulation: ${escapeHtml(result.flow_record_window.start || "unknown")}
            to ${escapeHtml(result.flow_record_window.end || "unknown")}.</p>
            ${result.quality_flags.some((flag) => flag !== 0) ? '<p class="muted">Suspect or degraded observations were explicitly included in this exploratory scenario; their provider quality warnings still apply.</p>' : ""}
            <p class="muted">Paired-window means are removed; seasonality and trends remain. This is an association
            between measured elevation and modelled flow, not discharge measured by SWOT, model skill or a rating curve.</p>`;
          if (result.pairs.length) comparison.innerHTML += `<table class="ffa"><thead><tr><th>UTC day</th>
            <th>Mean level (m)</th><th>Simulated flow (m³/s)</th><th>Passes</th></tr></thead><tbody>${result.pairs.map((pair) =>
            `<tr><td>${escapeHtml(pair.date)}</td><td>${escapeHtml(fmt(pair.wse_m, 3))}</td>
            <td>${escapeHtml(fmt(pair.flow_m3_s, 3))}</td><td>${pair.passes.length}</td></tr>`).join("")}</tbody></table>`;
        }
      } catch (err) {
        if (current()) comparison.textContent = "Could not compare the records. Try again when both sources are available.";
        console.warn("SWOT flow comparison:", err?.message);
      } finally {
        if (current()) { compare.disabled = false; quality.disabled = false; }
      }
    });
    part(t, "river-swot-btn").hidden = true;
    setCard(card, "ready");
  } catch (err) {
    if (!current()) return;
    console.warn("SWOT river card:", err?.message);
    setCard(card, "error", { message: "Could not read the SWOT sources.", retry: () => showSwot(t) });
  }
}

function loadRecord(t) {
  const r = runs[t];
  const reach = r.reach;
  if (!reach) return;
  if (r.recordFor === reach.river_id) return r.recordPromise;
  r.recordFor = reach.river_id;
  const my = r.run;
  const card = part(t, "river-record");
  setCard(card, "loading", { message: "Asking GEOGLOWS for 86 years of simulated daily flow (10 to 20 s)…" });
  r.recordPromise = (async () => {
  try {
    const res = await call("river", { op: "record", args: { river_id: reach.river_id } });
    if (my !== r.run || r.reach !== reach) return;
    if (res.error) {
      r.recordFor = null;
      setCard(card, "empty", { message: res.error });
      return;
    }
    r.record = res;
    renderRecord(t, res);
  } catch (err) {
    if (my !== r.run || r.reach !== reach) return;
    r.recordFor = null;
    console.warn("GEOGLOWS record:", err && err.message);
    setCard(card, "error", { message: "GEOGLOWS did not answer this time; it is slow now and then.", retry: () => loadRecord(t) });
  }
  })();
  return r.recordPromise;
}

function renderRecord(t, res) {
  const card = part(t, "river-record");
  const st = res.stats || {};
  const fdc = res.fdc || {};
  part(t, "river-kpis").innerHTML = [
    ["mean", `${fmt(st.mean)} m³/s`, `${res.start} to ${res.end}`],
    ["Q95 (low)", `${fmt(fdc.q95)} m³/s`, "exceeded 95 % of days"],
    ["Q10 (high)", `${fmt(fdc.q10)} m³/s`, "exceeded 10 % of days"],
    ["record max", `${fmt(st.max)} m³/s`, `over ${fmt(res.years, 1)} simulated years`],
  ].map(([l, v, s]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${escapeHtml(s)}</div></div>`).join("");
  setCard(card, "ready");

  const traces = [];
  if (res.series && res.series.t) {
    traces.push({ x: res.series.t, y: res.series.v, type: "scatter", mode: "lines", name: "daily (simulated)",
      line: { width: 1, color: "#1e88e5" }, hovertemplate: "%{x}<br>%{y:.3~f} m³/s<extra></extra>" });
  }
  if (res.annual_max && res.annual_max.year && res.annual_max.year.length > 1) {
    const peaks = annualMaxPoints(res.annual_max);
    traces.push({ x: peaks.x, y: res.annual_max.v, type: "scatter", mode: "markers", meta: { mapDate: peaks.onDay },
      name: "annual maximum", marker: { size: 4, color: "#0d47a1" },
      hovertemplate: (peaks.onDay ? "%{x|%d %b %Y}" : "%{x|%Y}") + ": %{y:.3~f} m³/s<extra></extra>" });
  }
  plot(`plot-${t}-river`, traces, { height: 230, yaxis: { title: { text: "m³/s" } }, legend: { orientation: "h", y: 1.15 } },
    `river-${res.river_id}-simulated`);

  const table = part(t, "river-ffa");
  const ffa = res.ffa;
  if (ffa && ffa.fits) {
    const rps = ffa.return_periods, gv = ffa.fits.gev_lmoments || {}, lp = ffa.fits.lp3 || {};
    part(t, "river-ffa-n").textContent = `${ffa.n_years} simulated annual maxima, m³/s`;
    table.innerHTML = `<thead><tr><th>T (yr)</th><th>GEV L-moments</th><th>LP3 (90 % CI)</th></tr></thead><tbody>` +
      rps.map((rp, i) => `<tr><td>${rp}</td><td>${gv.q ? fmt(gv.q[i]) : "—"}</td>` +
        `<td>${lp.q ? `${fmt(lp.q[i])} <span class="ci">[${fmt(lp.ci[i][0])}, ${fmt(lp.ci[i][1])}]</span>` : "—"}</td></tr>`).join("") +
      "</tbody>";
    const tools = part(t, "river-tools");
    tools.replaceChildren();
    addTableDownload(tools, table, `river-${res.river_id}-return-periods.csv`);
  } else {
    part(t, "river-ffa-n").textContent = "";
    table.innerHTML = `<tbody><tr><td class="muted">Too few complete years for a frequency fit.</td></tr></tbody>`;
  }

  if (fdc.exceedance && fdc.q) {
    plot(`plot-${t}-river-fdc`, [{ x: fdc.exceedance, y: fdc.q, mode: "lines", line: { color: "#1e88e5", width: 2 },
      hovertemplate: "%{x:.1f} % of days<br>%{y:.3~f} m³/s<extra></extra>" }], {
      height: 200, xaxis: { title: { text: "% of days exceeded" }, range: [0, 100] },
      yaxis: { title: { text: "m³/s" }, type: "log" }, showlegend: false,
    }, `river-${res.river_id}-flow-duration`);
  }
  const reg = res.monthly_regime;
  if (reg && reg.mean) {
    plot(`plot-${t}-river-regime`, [
      { x: MONTHS, y: reg.p90, type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x: MONTHS, y: reg.p10, type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty",
        fillcolor: "rgba(30,136,229,0.18)", name: "10th to 90th percentile", hoverinfo: "skip" },
      { x: MONTHS, y: reg.mean, type: "scatter", mode: "lines+markers", name: "monthly mean", line: { color: "#0d47a1" },
        hovertemplate: "%{x}: %{y:.3~f} m³/s<extra></extra>" },
    ], { height: 200, yaxis: { title: { text: "m³/s" } }, legend: { orientation: "h", y: 1.2 } },
    `river-${res.river_id}-regime`);
  }
  part(t, "river-foot").textContent = `${(res.notes || [])[0] || ""} Data: ${RECORD_CREDIT}.`;
  for (const m of res.methods || []) if (m && m.name) addMethodOnce(TARGETS[t].methods, m);
}

async function traceToSea(t) {
  const r = runs[t];
  const reach = r.reach;
  if (!reach) return;
  const my = r.run;
  const btn = part(t, "river-trace-btn");
  const out = part(t, "river-trace-out");
  btn.disabled = true;
  out.innerHTML = `<p class="muted"><span class="spinner" aria-hidden="true"></span> Following the river down the network ` +
    `and looking for dams on the way (reads the basin's routing tables, a few MB)…</p>`;
  try {
    await ensureCatalogInWorker();
    const res = await call("river", { op: "trace", args: { river_id: reach.river_id, lat: reach.lat, lon: reach.lon } });
    if (my !== r.run) return;
    btn.disabled = false;
    const coords = (res.geometry && res.geometry.coordinates) || [];
    if (coords.length >= 2) {
      if (!state.riversOn) setRiversVisible(true);
      drawRiverTrace(coords);
      drawRiverDams(res.dams || []);
    }
    renderTrace(t, res);
    return res;
  } catch (err) {
    if (my !== r.run) return null;
    btn.disabled = false;
    out.innerHTML = `<p class="status error">Could not trace this river: ${escapeHtml(err.message)}</p>`;
    throw err;
  }
}

// Trace the open gauge's ("st") or place's ("pt") river to the sea from outside the River tab: the map card's
// button (#548). Draws on the map and fills the tab as the tab's own button does; resolves to the answer.
export function traceRiver(t) {
  return traceToSea(t);
}

function renderTrace(t, res) {
  const out = part(t, "river-trace-out");
  const area = res.upstream_area_km2;
  const gauges = (res.gauges || []).filter((g) => state.byKey.has(`${g.source}/${g.station_id}`));
  const shown = gauges.slice(0, 12);
  const list = shown.map((g, i) => {
    const s = sourceStyle(g.source);
    return `<li><button type="button" class="nearest-open" data-i="${i}">` +
      `<span class="nearest-name">${escapeHtml(g.name || g.station_id)}</span><span class="muted">${escapeHtml(s.label)}</span>` +
      `<span class="dist">km ${fmt(g.along_km, 0)}</span></button></li>`;
  }).join("");
  const { notable, others } = notableDams(res.dams);
  const damsShown = notable.slice(0, 12);
  const unlisted = others + notable.length - damsShown.length;
  const damList = damsShown.map((d, i) =>
    `<li><button type="button" class="nearest-open" data-i="${i}">` +
    `<span class="nearest-name">${escapeHtml(damName(d))}</span><span class="muted">${escapeHtml(damFacts(d))}</span>` +
    `<span class="dist">km ${fmt(d.along_km, 0)}</span></button></li>`).join("");
  const info = res.dams_info || {};
  const up = res.upstream_dams || {};
  const countries = res.countries_info || {};
  const line = (text) => (text ? `<p class="muted">${escapeHtml(text)}</p>` : "");
  out.innerHTML =
    `<p>${escapeHtml(res.message || "")}</p>` +
    (area !== null && area !== undefined ? `<p class="muted">About ${fmt(area, 0)} km² drain to the starting reach.</p>` : "") +
    line(countries.available ? countries.summary : "") +
    line(up.summary) +
    (shown.length ? `<h4>Gauges on the way</h4><ol class="nearest river-gauges">${list}</ol>` : "") +
    (gauges.length > shown.length ? `<p class="muted">and ${gauges.length - shown.length} more further down.</p>` : "") +
    (damsShown.length ? `<h4>Dams on the way</h4><ol class="nearest river-dams">${damList}</ol>` : line(info.summary)) +
    (damsShown.length && unlisted
      ? line(`and ${unlisted} smaller or unnamed barrier${unlisted === 1 ? "" : "s"}, shown on the map.`) : "") +
    ((res.notes || []).length ? `<details><summary class="muted">Notes</summary><ul class="muted">${
      res.notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul></details>` : "") +
    `<p class="basin-foot muted">Path: TDX-Hydro (NGA) via GEOGLOWS v2, CC BY-SA 4.0, drawn here and not republished. ` +
    `${escapeHtml(DAMS_CREDIT)}. ${escapeHtml(BORDERS_CREDIT)}.</p>`;
  out.querySelectorAll(".river-gauges button").forEach((b) => {
    const g = shown[Number(b.dataset.i)];
    b.addEventListener("click", () => {
      keepTrace = true;
      try { actions.selectStation(stationKey(g), { fly: true }); } finally { keepTrace = false; }
    });
  });
  out.querySelectorAll(".river-dams button").forEach((b) => {
    const d = damsShown[Number(b.dataset.i)];
    b.addEventListener("click", () => { if (Number.isFinite(d.lat) && Number.isFinite(d.lon)) flyToPoint(d.lat, d.lon, { zoom: 12 }); });
  });
}

export function clearRiver() {
  for (const t of Object.keys(runs)) runs[t].run++;
  clearRiverTrace();
  clearRiverNetwork();
}

export function initRiver() {
  for (const t of Object.keys(TARGETS)) {
    const root = panel(t);
    if (!root) continue;
    root.addEventListener("tabchange", (e) => {
      if (e.detail.tab !== "river") return;
      loadRecord(t);
      for (const id of [`plot-${t}-river`, `plot-${t}-river-fdc`, `plot-${t}-river-regime`]) {
        const el = $(id);
        if (el && el.offsetParent !== null && el.data) Plotly.Plots.resize(el);
      }
    });
  }
  const toggle = $("toggle-rivers");
  if (toggle) toggle.checked = Boolean(state.riversOn);
}
