// All calls to the API. Every outcome of a question ends in exactly one onDone or onError,
// so the UI never stays stuck on "Writing answer".
import { readSse } from "./sse";
import type { DocumentInfo, DoneEvent, ErrorEvent, Role, Source } from "./types";

export type TurnError =
  | { kind: "busy"; message: string; retryAfter: number | null }   // 503 / model overloaded
  | { kind: "interrupted"; message: string }                       // text shown, then stopped
  | { kind: "empty_embedding"; message: string }                   // 502 from the embedder
  | { kind: "failed"; message: string }                            // not worth retrying soon
  | { kind: "bad_request"; message: string }                       // 400 / 422
  | { kind: "network"; message: string };                          // no response at all

export interface AskHandlers {
  onSources(sources: Source[]): void;
  onToken(text: string): void;
  onDone(done: DoneEvent): void;
  onError(error: TurnError): void;
}

export const NETWORK_MESSAGE = "Could not reach the server. Check your connection and try again.";
export const CLOSED_EARLY_MESSAGE = "The connection closed before the answer was finished.";

export async function askStream(question: string, role: Role, h: AskHandlers,
                                signal?: AbortSignal): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Role": role },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch {
    h.onError({ kind: "network", message: NETWORK_MESSAGE });
    return;
  }
  if (!response.ok || !response.body) {
    h.onError(await httpError(response));
    return;
  }

  let finished = false;
  let gotText = false;
  try {
    await readSse(response.body, ({ event, data }) => {
      if (finished) return;
      let body: unknown;
      try {
        body = JSON.parse(data);
      } catch {
        return;                                   // not JSON: ignore this event
      }
      if (event === "sources") {
        h.onSources((body as { sources?: Source[] }).sources ?? []);
      } else if (event === "token") {
        gotText = true;
        h.onToken(String((body as { text?: unknown }).text ?? ""));
      } else if (event === "done") {
        finished = true;
        h.onDone(body as DoneEvent);
      } else if (event === "error") {
        finished = true;
        h.onError(streamError(body as ErrorEvent, gotText));
      }
    });
  } catch {
    // the connection dropped while reading: handled below like an early close
  }
  if (!finished) {
    h.onError(gotText ? { kind: "interrupted", message: CLOSED_EARLY_MESSAGE }
                      : { kind: "network", message: NETWORK_MESSAGE });
  }
}

/** An error before the stream started: the HTTP status says what kind. */
export async function httpError(response: Response): Promise<TurnError> {
  const detail = await detailOf(response);
  if (response.status === 503) {
    const header = response.headers.get("Retry-After");
    const seconds = header !== null && /^\d+$/.test(header.trim()) ? Number(header) : null;
    // With Retry-After: busy, come back. Without: the server says waiting won't help.
    return seconds !== null
      ? { kind: "busy", message: detail ?? "The model is busy, please try again", retryAfter: seconds }
      : { kind: "failed", message: detail ?? "The service is unavailable." };
  }
  if (response.status === 502) {
    return { kind: "empty_embedding",
             message: detail ?? "The embedding service returned an unusable result." };
  }
  if (response.status === 400 || response.status === 422) {
    return { kind: "bad_request", message: detail ?? "The request was not accepted." };
  }
  return { kind: "failed", message: detail ?? `Request failed (${response.status}).` };
}

/** An `error` event after the stream started (app/answer.py). */
export function streamError(e: ErrorEvent, gotText: boolean): TurnError {
  const message = typeof e.message === "string" ? e.message : "The answer could not be completed.";
  if (!e.retryable) return { kind: "failed", message };
  if (e.partial || gotText) return { kind: "interrupted", message };
  return { kind: "busy", message, retryAfter: null };
}

async function detailOf(response: Response): Promise<string | null> {
  try {
    const body = await response.json();
    return typeof body?.detail === "string" ? body.detail : null;
  } catch {
    return null;
  }
}

export async function fetchDocuments(role: Role, signal?: AbortSignal): Promise<DocumentInfo[]> {
  const response = await fetch("/documents", { headers: { "X-User-Role": role }, signal });
  if (!response.ok) throw new Error(`documents: ${response.status}`);
  const body = (await response.json()) as { documents?: DocumentInfo[] };
  return body.documents ?? [];
}

export async function sendFeedback(runId: string, score: 0 | 1): Promise<boolean> {
  try {
    const response = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: runId, score }),
    });
    return response.ok;
  } catch {
    return false;
  }
}
