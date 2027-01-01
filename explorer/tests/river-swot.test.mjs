import test from "node:test";
import assert from "node:assert/strict";
import { makeSwotLoader } from "../src/river-swot.js";

const GREY = "570053653";
const BULLER = "570072056";
const SWORD = "57203000041";
const WINDOW = ["2024-06-01T00:00:00Z", "2024-08-31T00:00:00Z"];
const match = { status: "matched", sword_id: SWORD };
const point = { time: "2024-07-15T03:00:00Z", wse: 14.5, quality_flag: 0, units: { wse: "m" } };

test("two opens on Grey share a crosswalk download, and dates, levels and flag zero survive", async () => {
  const lookups = [], observations = [];
  const load = makeSwotLoader(async (id) => { lookups.push(id); return match; }, async (...args) => {
    observations.push(args);
    return { status: "ok", observations: [point, { ...point, quality_flag: null }, { ...point, wse: null }] };
  });
  const a = load(Number(GREY), ...WINDOW), b = load(GREY, ...WINDOW);
  for (const result of await Promise.all([a, b])) {
    assert.deepEqual(result, { status: "ok", swordId: SWORD, rows: [point] });
  }
  await load(GREY, ...WINDOW);
  assert.deepEqual(lookups, [GREY]);
  assert.deepEqual(observations, Array(3).fill([SWORD, ...WINDOW]));
});

test("Buller and outside coverage skip Hydrocron", async () => {
  const load = makeSwotLoader(async (id) => ({ status: id === BULLER ? "no_nearby_river" : "outside_coverage" }),
    () => assert.fail("Hydrocron should not be called"));
  assert.deepEqual(await load(BULLER, ...WINDOW), { status: "no_mapping", reason: "no_nearby_river" });
  assert.deepEqual(await load("123456789", ...WINDOW), { status: "no_mapping", reason: "outside_coverage" });
});

test("matched empty window and incomplete returned rows are distinguished", async () => {
  const loadEmpty = makeSwotLoader(async () => match, async () => ({ status: "no_observations" }));
  const loadIncomplete = makeSwotLoader(async () => match,
    async () => ({ status: "ok", observations: [{ ...point, time: null }] }));
  assert.deepEqual(await loadEmpty(GREY, ...WINDOW), { status: "no_observations" });
  assert.deepEqual(await loadIncomplete(GREY, ...WINDOW), { status: "no_complete_observations" });
});

test("Archive errors are retriable; Hydrocron errors do not invalidate a successful mapping", async () => {
  let lookups = 0, observations = 0;
  const load = makeSwotLoader(async () => {
    if (++lookups === 1) throw new Error("Archive offline");
    return match;
  }, async () => {
    if (++observations === 1) throw new Error("Hydrocron offline");
    return { status: "ok", observations: [point] };
  });
  await assert.rejects(load(GREY, ...WINDOW), /Archive offline/);
  await assert.rejects(load(GREY, ...WINDOW), /Hydrocron offline/);
  assert.equal((await load(GREY, ...WINDOW)).status, "ok");
  assert.equal(lookups, 2);
});
