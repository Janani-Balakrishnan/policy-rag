import { describe, expect, it, vi } from "vitest";
import { askStream, httpError, streamError } from "../api/client";
import { controlledStream, doneEvent, json, mockFetch, SOURCES, streamResponse } from "./helpers";

function handlers() {
  return { onSources: vi.fn(), onToken: vi.fn(), onDone: vi.fn(), onError: vi.fn() };
}

describe("httpError", () => {
  it("503 with Retry-After is busy, with the wait in seconds", async () => {
    expect(await httpError(json(503, { detail: "The model is busy, please try again" }, { "Retry-After": "8" })))
      .toEqual({ kind: "busy", message: "The model is busy, please try again", retryAfter: 8 });
  });
  it("503 without Retry-After is a failure (waiting won't help)", async () => {
    expect((await httpError(json(503, { detail: "The language model request failed." }))).kind).toBe("failed");
  });
  it("502 is the empty-embedding state", async () => {
    expect((await httpError(json(502, { detail: "The embedding service returned an empty vector; nothing was searched or stored." }))).kind)
      .toBe("empty_embedding");
  });
  it("400 is a bad request, with the server's message", async () => {
    expect(await httpError(json(400, { detail: "Unknown role" }))).toEqual({ kind: "bad_request", message: "Unknown role" });
  });
  it("a non-JSON body still gives a message", async () => {
    expect(await httpError(new Response("oops", { status: 500 }))).toEqual({ kind: "failed", message: "Request failed (500)." });
  });
});

describe("streamError", () => {
  it("is interrupted once text was shown, busy before, failed when not retryable", () => {
    expect(streamError({ message: "m", retryable: true }, true).kind).toBe("interrupted");
    expect(streamError({ message: "m", retryable: true, partial: true }, false).kind).toBe("interrupted");
    expect(streamError({ message: "m", retryable: true }, false)).toEqual({ kind: "busy", message: "m", retryAfter: null });
    expect(streamError({ message: "m", retryable: false }, false).kind).toBe("failed");
  });
});

describe("askStream", () => {
  it("sends the role header and reports sources, tokens and done", async () => {
    const fetch = mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }], ["token", { text: "You get " }], ["token", { text: "18 days [S1]." }],
      ["done", doneEvent()]]) });
    const h = handlers();
    await askStream("How much leave?", "hr", h);
    const init = fetch.mock.calls[0]![1]!;
    expect((init.headers as Record<string, string>)["X-User-Role"]).toBe("hr");
    expect(JSON.parse(init.body as string)).toEqual({ question: "How much leave?" });
    expect(h.onSources).toHaveBeenCalledWith(SOURCES);
    expect(h.onToken.mock.calls.map((c) => c[0]).join("")).toBe("You get 18 days [S1].");
    expect(h.onDone).toHaveBeenCalledTimes(1);
    expect(h.onError).not.toHaveBeenCalled();
  });

  it("a stream that closes after some text, without done, is interrupted", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([["sources", { sources: SOURCES }], ["token", { text: "You get" }]]) });
    const h = handlers();
    await askStream("q", "all", h);
    expect(h.onError).toHaveBeenCalledWith(expect.objectContaining({ kind: "interrupted" }));
  });

  it("a network failure is reported once", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const h = handlers();
    await askStream("q", "all", h);
    expect(h.onError).toHaveBeenCalledTimes(1);
    expect(h.onError.mock.calls[0]![0].kind).toBe("network");
  });

  it("ignores events after done", async () => {
    const s = controlledStream();
    mockFetch({ "/ask/stream": () => s.response });
    const h = handlers();
    const running = askStream("q", "all", h);
    s.send("done", doneEvent());
    s.send("error", { message: "late", retryable: true });
    s.close();
    await running;
    expect(h.onDone).toHaveBeenCalledTimes(1);
    expect(h.onError).not.toHaveBeenCalled();
  });
});
