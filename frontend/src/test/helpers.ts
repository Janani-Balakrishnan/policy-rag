// Test helpers: fake fetch responses, including Server-Sent Event streams we control.
import { vi } from "vitest";

const enc = new TextEncoder();

export const sse = (event: string, data: unknown) =>
  `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

/** A Response whose body we feed by hand: send() an event, close() the stream. */
export function controlledStream() {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(c) { controller = c; } });
  return {
    response: new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    send(event: string, data: unknown) { controller.enqueue(enc.encode(sse(event, data))); },
    raw(text: string) { controller.enqueue(enc.encode(text)); },
    close() { controller.close(); },
  };
}

/** A finished SSE response with these events. */
export function streamResponse(events: [string, unknown][]) {
  const s = controlledStream();
  for (const [e, d] of events) s.send(e, d);
  s.close();
  return s.response;
}

export const json = (status: number, body: unknown, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });

export const SOURCES = [
  { id: "S1", filename: "leave-policy.pdf", page: 2, text: "Employees get 18 days of annual leave per year." },
  { id: "S2", filename: "sick-leave.pdf", page: 1, text: "Sick leave: 12 days a year. ".repeat(20) },
];

export const doneEvent = (over: Record<string, unknown> = {}) => ({
  answer: "You get 18 days of annual leave [S1].", grounded: true, reason: null,
  citations: [{ id: "S1", filename: "leave-policy.pdf", page: 2 }], gate: "both",
  model: "gemini-3.5-flash-lite",
  timings_ms: { embed: 120, keyword: 8, vector: 14, rerank: 210, llm_first_token: 900, llm: 1500 },
  llm_calls: "main:200:1500ms", run_id: "4f1c2a9e-1111-4222-8333-944455556666", ...over,
});

/** Route fetch calls by URL. Each handler gets the URL and init; returns a Response. */
export function mockFetch(routes: Record<string, (init?: RequestInit) => Response | Promise<Response>>) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const route = Object.keys(routes).find((r) => url.startsWith(r));
    if (!route) throw new Error(`unexpected fetch ${url}`);
    return routes[route]!(init);
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}
