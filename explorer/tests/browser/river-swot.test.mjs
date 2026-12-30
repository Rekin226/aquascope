import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const origin = "http://aquascope.test";
const root = new URL("../../", import.meta.url);

test("SWOT river card shows measured levels and separates empty and error states", async (t) => {
  const modulePath = process.env.AQ_PLAYWRIGHT_MODULE;
  const { chromium } = await import(modulePath ? pathToFileURL(modulePath).href : "playwright");
  const browser = await chromium.launch({ executablePath: process.env.AQ_CHROMIUM_EXECUTABLE || undefined });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(5000);
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === "/") {
        const html = await readFile(new URL("index.html", root), "utf8");
        return route.fulfill({ contentType: "text/html", body: html
          .replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, "").replace(/<link\b[^>]*>/g, "") });
      }
      if (url.pathname === "/config.js" || /^\/src\/[\w-]+\.js$/.test(url.pathname)) {
        return route.fulfill({ path: fileURLToPath(new URL(url.pathname.slice(1), root)), contentType: "text/javascript" });
      }
      return route.abort();
    });
    await page.goto(origin);
    await page.evaluate(async () => {
      globalThis.messages = [];
      globalThis.mode = "ok";
      globalThis.flowMode = "unavailable";
      globalThis.Plotly = { react() {} };
      globalThis.Worker = class {
        postMessage(msg) {
          const reply = (type, result) => queueMicrotask(() => this.onmessage({ data: {
            id: msg.id, type, result, message: type === "error" ? result : undefined,
          } }));
          messages.push(msg);
          if (msg.type === "init") return reply("ready");
          if (msg.type === "river" && msg.op === "snap") return reply("result", {
            snapped: true, river_id: msg.args.lat === -42 ? 570053653 : 570072056,
            snap_lat: msg.args.lat, snap_lon: 171, distance_m: 10,
          });
          if (msg.type === "swot_reach") return reply("result", msg.river_id === "570053653"
            ? { status: "matched", sword_id: "57203000041" } : { status: "no_nearby_river" });
          if (msg.type === "river" && msg.op === "record" && flowMode === "ok") {
            return reply("result", { river_id: msg.args.river_id, unit: "m3/s", stats: {},
              start: "1940-01-01", end: "2026-12-07", years: 86 });
          }
          if (msg.type === "swot_flow") {
            const result = { status: "ok", pearson_r: -0.75, n_pairs: 10, min_pairs: 10,
              first_date: "2026-01-01", last_date: "2026-11-01", selected_passes: 11, pairs: [],
              flow_source: "GEOGLOWS v2 retrospective simulation", river_id: msg.river_id,
              quality_flags: msg.quality_flags,
              quality_counts: { "0": 11, "1": 2 }, selected_quality_counts: { "0": 11 },
              flow_record_window: { start: "1940-01-01", end: "2026-12-01" },
              window: { start: msg.start_time, end: msg.end_time }, units: { flow: "m3/s" } };
            if (globalThis.delayComparison) {
              globalThis.releaseComparison = () => reply("result", result);
              return;
            }
            return reply("result", result);
          }
          if (msg.type === "hydrocron") {
            if (mode === "error") return reply("error", "source unavailable");
            if (mode === "empty") return reply("result", { status: "no_observations" });
            return reply("result", { status: "ok", feature: "Reach", feature_id: "57203000041", observations: [
              { time: "2024-07-15T03:00:00Z", wse: 14.5, quality_flag: 0, units: { wse: "m" } },
            ] });
          }
          return reply("result", { error: "mocked river flow unavailable" });
        }
      };
      const { startRiver, initRiver } = await import("/src/river.js?v=__BUILD__");
      const { revealPanel } = await import("/src/shell.js?v=__BUILD__");
      const panel = document.getElementById("panel-point");
      panel.hidden = false;
      initRiver();
      const tab = panel.querySelector('[role="tab"][data-tab="river"]');
      globalThis.openReach = async (lat, display = "ok") => {
        globalThis.mode = display;
        revealPanel();
        const result = await startRiver("pt", lat, 171);
        if (!result?.snapped) throw new Error("Failed to snap the test reach");
        tab.setAttribute("aria-selected", "true");
        let el = document.getElementById("pt-river");
        while (el && el !== panel) { el.hidden = false; el = el.parentElement; }
      };
    });
    const feature = page.locator("#pt-river .river-swot");
    const clickLoad = () => feature.getByRole("button", { name: "Load recent observations" }).click();
    await page.evaluate(() => globalThis.openReach(-42));
    await clickLoad();
    await feature.getByRole("cell", { name: "2024-07-15T03:00:00Z" }).waitFor({ state: "attached" });
    assert.equal(await feature.getByRole("cell", { name: "14.5 m" }).count(), 1);
    assert.equal(await feature.getByRole("cell", { name: "0", exact: true }).count(), 1);
    assert.equal(await feature.getByText("3 bad (do not use)", { exact: false }).count(), 1);

    await page.evaluate(() => globalThis.openReach(-41));
    await clickLoad();
    await feature.getByText("did not find an unambiguous SWORD match", { exact: false }).waitFor({ state: "attached" });
    assert.equal(await page.evaluate(() => messages.filter((m) => m.type === "hydrocron").length), 1);

    await page.evaluate(() => globalThis.openReach(-42, "empty"));
    await clickLoad();
    await feature.getByText("no observations in the past 90 days", { exact: false }).waitFor({ state: "attached" });
    assert.equal(await page.evaluate(() => messages.filter((m) => m.type === "swot_reach" && m.river_id === "570053653").length), 1);

    await page.evaluate(() => globalThis.openReach(-42, "error"));
    await clickLoad();
    await feature.getByText("Could not read the SWOT sources.").waitFor({ state: "attached" });
    await page.evaluate(() => { globalThis.mode = "ok"; });
    await feature.getByRole("button", { name: "Retry" }).click();
    await feature.getByRole("cell", { name: "14.5 m" }).waitFor({ state: "attached" });

    await t.test("comparison requests a year only on click, labels its model and reuses the daily record", async () => {
      await page.evaluate(() => { globalThis.flowMode = "ok"; });
      const before = await page.evaluate(() => messages.filter((m) => m.type === "hydrocron").length);
      await feature.getByRole("button", { name: "Compare past year with simulated daily flow" }).click();
      await feature.getByText("Pearson r = -0.750", { exact: false }).waitFor({ state: "attached" });
      assert.equal(await page.evaluate(() => messages.filter((m) => m.type === "hydrocron").length), before + 1);
      const request = await page.evaluate(() => messages.findLast((m) => m.type === "swot_flow"));
      assert.equal((Date.parse(request.end_time) - Date.parse(request.start_time)) / 86400000, 365);
      assert.equal(request.river_id, "570053653");
      assert.equal(request.hydrocron.feature_id, "57203000041");
      assert.deepEqual(request.quality_flags, [0]);
      assert.equal(await feature.getByText("not discharge measured by SWOT", { exact: false }).count(), 1);
      const records = await page.evaluate(() => messages.filter((m) => m.type === "river" && m.op === "record").length);
      await feature.locator(".river-swot-quality").selectOption("0,1");
      await feature.getByRole("button", { name: "Compare past year with simulated daily flow" }).click();
      await feature.getByText("Pearson r = -0.750", { exact: false }).waitFor({ state: "attached" });
      assert.equal(await page.evaluate(() => messages.filter((m) => m.type === "river" && m.op === "record").length), records);
      assert.deepEqual(await page.evaluate(() => messages.findLast((m) => m.type === "swot_flow").quality_flags), [0, 1]);
      if (process.env.AQ_SWOT_SCREENSHOT) {
        const style = await page.addStyleTag({ content: await readFile(new URL("style.css", root), "utf8") });
        const previousViewport = page.viewportSize();
        try {
          await page.setViewportSize({ width: 1280, height: 1400 });
          assert.equal(await page.evaluate(() => document.body.classList.contains("panel-collapsed")), false);
          assert.equal(await feature.locator(".river-swot-quality").isVisible(), true);
          assert.equal(await feature.locator(".river-swot-comparison").isVisible(), true);
          await feature.scrollIntoViewIfNeeded();
          await feature.screenshot({ path: process.env.AQ_SWOT_SCREENSHOT });
        } finally {
          await style.evaluate((el) => el.remove());
          await page.setViewportSize(previousViewport);
        }
      }
    });

    await t.test("a comparison returning after a fast reach change cannot write into the new card", async () => {
      await page.evaluate(() => { globalThis.delayComparison = true; });
      await feature.getByRole("button", { name: "Compare past year with simulated daily flow" }).click();
      await page.waitForFunction(() => typeof globalThis.releaseComparison === "function");
      await page.evaluate(() => globalThis.openReach(-41));
      await page.evaluate(() => { globalThis.releaseComparison(); globalThis.delayComparison = false; });
      await clickLoad();
      await feature.getByText("did not find an unambiguous SWORD match", { exact: false }).waitFor({ state: "attached" });
      assert.equal(await feature.getByText("Pearson", { exact: false }).count(), 0);
    });
  } finally {
    await browser.close();
  }
});
