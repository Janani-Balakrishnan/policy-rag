// Shapes of what the API sends (app/answer.py, app/main.py). Kept in one place so a change
// on the server side shows up here as a type error.

export type Role = "all" | "hr";

export interface Source {
  id: string;          // "S1".."Sn", in prompt order
  filename: string;
  page: number;
  text: string;        // the chunk as stored: redacted at ingestion
}

/** Which side of the not-found gate decided: see answer.gate_decision. */
export type Gate = "rerank" | "vector" | "both" | "both_failed";

export interface DoneEvent {
  answer: string;
  grounded: boolean;
  /** null = a real answer; otherwise why it is the fixed not-found reply. */
  reason: null | "below_threshold" | "model_not_found";
  citations?: { id: string; filename: string; page: number }[];
  gate: Gate | null;
  model: string | null;
  timings_ms: Record<string, number>;
  llm_calls: string;   // e.g. "main:503:1204ms,retry:200:850ms" or "-"
  run_id: string | null;
}

export interface ErrorEvent {
  message: string;
  retryable: boolean;
  partial?: boolean;
}

export interface DocumentInfo {
  filename: string;
  pages: number;
  chunks: number;
  roles: string[];
}
