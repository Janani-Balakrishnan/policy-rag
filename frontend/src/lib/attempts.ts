// Parses the attempt log from the done event's `llm_calls`, written by
// app/gemini_retry.py Attempt.describe():
//   "main:200:850ms"              one attempt, OK
//   "main:503:1204ms,retry:200:850ms"
//   "main:timeout:6001ms,retry:skipped_no_time"   (skipped attempts have no time)
//   "-"                           no LLM call (the gate said not found)

export interface Attempt {
  label: string;        // main | retry | fallback
  status: string;       // "200", "503", "timeout", "cut", "skipped_..."
  ms: number | null;
  ok: boolean;
}

export function parseAttempts(log: string | null | undefined): Attempt[] {
  if (!log || log === "-") return [];
  return log.split(",").map((part) => {
    const [label = "?", status = "?", time] = part.split(":");
    const ms = time && /^\d+ms$/.test(time) ? Number(time.slice(0, -2)) : null;
    return { label, status, ms, ok: status === "200" };
  });
}

export function describeStatus(a: Attempt): string {
  if (a.ok) return "OK";
  if (a.status === "timeout") return "timed out";
  if (a.status === "cut") return "cut off";
  if (a.status.startsWith("skipped")) return "skipped";
  if (/^\d+$/.test(a.status)) return `HTTP ${a.status}`;
  return a.status;
}

/** Stage timings in a fixed, readable order (the done event's timings_ms). */
export const STAGES: { key: string; label: string }[] = [
  { key: "embed", label: "Embed question" },
  { key: "keyword", label: "Keyword search" },
  { key: "vector", label: "Vector search" },
  { key: "rerank", label: "Rerank" },
  { key: "llm_first_token", label: "First token" },
  { key: "llm", label: "Full answer" },
];

export function stageRows(timings: Record<string, number> | undefined) {
  const t = timings ?? {};
  const rows = STAGES.filter((s) => typeof t[s.key] === "number")
    .map((s) => ({ ...s, ms: t[s.key] as number }));
  const max = Math.max(1, ...rows.map((r) => r.ms));
  return rows.map((r) => ({ ...r, fraction: r.ms / max }));
}

export function describeGate(gate: string | null | undefined): string {
  switch (gate) {
    case "both": return "Passed: both the reranker and the vector similarity cleared their thresholds";
    case "rerank": return "Passed on the reranker score";
    case "vector": return "Passed on the vector similarity";
    case "both_failed": return "Stopped: no passage cleared either threshold, so the model was not called";
    default: return "Not recorded";
  }
}
