import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const origin = "http://aquascope.test";
const root = new URL("../../", import.meta.url);

test("SWOT river card shows measured levels and separates empty and error states", async () => {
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
          if (msg.type === "hydrocron") {
            if (mode === "error") return reply("error", "source unavailable");
            if (mode === "empty") return reply("result", { status: "no_observations" });
            return reply("result", { status: "ok", observations: [
              { time: "2024-07-15T03:00:00Z", wse: 14.5, quality_flag: 0, units: { wse: "m" } },
            ] });
          }
          return reply("result", { error: "mocked river flow unavailable" });
        }
      };
      const { startRiver, initRiver } = await import("/src/river.js?v=__BUILD__");
      const panel = document.getElementById("panel-point");
      panel.hidden = false;
      initRiver();
      const tab = panel.querySelector('[role="tab"][data-tab="river"]');
      globalThis.openReach = async (lat, display = "ok") => {
        globalThis.mode = display;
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
  } finally {
    await browser.close();
  }
});
