// The versioned NZ crosswalk is stable for a page session. Cache the in-flight
// lookup too, and drop failures so Retry can make a fresh request.
export function makeSwotLoader(lookup, observe) {
  const mappings = new Map();
  function mapping(id) {
    if (!mappings.has(id)) {
      if (mappings.size >= 128) mappings.delete(mappings.keys().next().value);
      const request = Promise.resolve().then(() => lookup(id)).catch((err) => {
        if (mappings.get(id) === request) mappings.delete(id);
        throw err;
      });
      mappings.set(id, request);
    }
    return mappings.get(id);
  }
  return async (riverId, start, end) => {
    const match = await mapping(String(riverId));
    if (match.status !== "matched") return { status: "no_mapping", reason: match.status };
    if (!/^[0-9]{11}$/.test(match.sword_id ?? "")) throw new Error("Invalid SWORD reach ID");
    const response = await observe(match.sword_id, start, end);
    if (response.status === "no_observations") return { status: "no_observations" };
    if (response.status !== "ok") throw new Error("Unexpected Hydrocron response");
    if (response.feature !== "Reach" || response.feature_id !== match.sword_id) {
      throw new Error("Hydrocron returned a different feature");
    }
    const rows = response.observations
      .filter((row) => row.time && Number.isFinite(row.wse) && row.quality_flag != null && row.units?.wse)
      .sort((a, b) => a.time.localeCompare(b.time));
    return rows.length ? { status: "ok", swordId: match.sword_id, rows, hydrocron: response } : { status: "no_complete_observations" };
  };
}

export function comparisonText(result) {
  if (result.status === "record_not_loaded") return "Reload the simulated flow record, then try the comparison again.";
  const count = `${result.n_pairs} paired UTC days`;
  if (result.status === "insufficient_pairs") {
    return `${count}; AquaScope requires ${result.min_pairs} for this exploratory comparison. No correlation reported.`;
  }
  if (result.status !== "ok") return `${count}; correlation is undefined because a paired series has no usable variation.`;
  return `Pearson r = ${result.pearson_r.toFixed(3)} across ${count} (${result.first_date} to ${result.last_date}).`;
}
