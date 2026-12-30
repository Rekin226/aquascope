import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { deskQualityHtml } from "../src/desk-quality.js";

test("old Desk payloads keep their existing presentation", () => {
  assert.equal(deskQualityHtml(undefined), "");
  assert.equal(deskQualityHtml(null), "");
});

test("unavailable retained quality is visible and escaped", () => {
  const html = deskQualityHtml({ status: "unavailable", reason: "No <quality> column" });
  assert.match(html, /Quality sensitivity unavailable/);
  assert.match(html, /No &lt;quality&gt; column/);
  assert.doesNotMatch(html, /<quality>/);
});

test("the explicit alternative and sample loss are stated without reclassifying other flags", () => {
  const html = deskQualityHtml({ status: "available", excluded_days: 74, years_lost_after_exclusion: [2005] });
  assert.match(html, /provisional, estimated and unknown observations on other days remain/);
  assert.match(html, /Excluded 74 days; 1 calendar years/);
});

test("both Desk panel branches render the engine result", () => {
  const source = readFileSync(new URL("../src/studio.js", import.meta.url), "utf8");
  assert.equal(source.split("deskQualityHtml(d.quality_sensitivity)").length - 1, 2);
});
