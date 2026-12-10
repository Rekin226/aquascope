// Presentation of the Python engine's explicit scenario; no filtering or fitting here.
import { escapeHtml } from "./core.js?v=__BUILD__";

export function deskQualityHtml(comparison) {
  if (!comparison || typeof comparison !== "object") return "";
  if (comparison.status === "unavailable") {
    return `<p class="muted desk-quality">Quality sensitivity unavailable: ${escapeHtml(comparison.reason || "No retained quality record.")}</p>`;
  }
  if (comparison.status !== "available") return "";
  const lost = comparison.years_lost_after_exclusion || [];
  return `<p class="muted desk-quality">Quality alternative: exclude UTC days containing suspect observations; provisional, estimated and unknown observations on other days remain. ` +
    `Excluded ${escapeHtml(String(comparison.excluded_days))} days; ${escapeHtml(String(lost.length))} calendar years no longer meet the stored fit's coverage rule.</p>`;
}
