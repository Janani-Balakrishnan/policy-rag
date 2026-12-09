import { describe, expect, it } from "vitest";
import { readSse, SseParser } from "../api/sse";

describe("SseParser", () => {
  it("parses one event", () => {
    const p = new SseParser();
    expect(p.push('event: token\ndata: {"text":"Hi"}\n\n')).toEqual([{ event: "token", data: '{"text":"Hi"}' }]);
  });

  it("buffers an event split across network chunks, even mid-line", () => {
    const p = new SseParser();
    expect(p.push("event: tok")).toEqual([]);
    expect(p.push('en\ndata: {"te')).toEqual([]);
    expect(p.hasPartial).toBe(true);
    expect(p.push('xt":"a"}\n')).toEqual([]);
    expect(p.push("\n")).toEqual([{ event: "token", data: '{"text":"a"}' }]);
    expect(p.hasPartial).toBe(false);
  });

  it("returns several events from one chunk, in order", () => {
    const p = new SseParser();
    const out = p.push("event: a\ndata: 1\n\nevent: b\ndata: 2\n\n");
    expect(out.map((e) => e.event)).toEqual(["a", "b"]);
  });

  it("accepts CRLF and CR line endings", () => {
    const p = new SseParser();
    expect(p.push("event: a\r\ndata: 1\r\n\r\n")).toEqual([{ event: "a", data: "1" }]);
    expect(p.push("event: b\rdata: 2\r\r")).toEqual([{ event: "b", data: "2" }]);
  });

  it("joins multi-line data with newlines and drops one leading space only", () => {
    const p = new SseParser();
    expect(p.push("data: line 1\ndata:  line 2\n\n")).toEqual([{ event: "message", data: "line 1\n line 2" }]);
  });

  it("ignores comments (keep-alives) and blocks without data", () => {
    const p = new SseParser();
    expect(p.push(": ping\n\nevent: x\n\n")).toEqual([]);
  });

  it("reads a whole stream and reports a stream that stopped mid-event", async () => {
    const enc = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(enc.encode("event: a\ndata: 1\n\nevent: b\nda"));
        c.close();
      },
    });
    const seen: string[] = [];
    const { partial } = await readSse(body, (e) => seen.push(e.event));
    expect(seen).toEqual(["a"]);
    expect(partial).toBe(true);
  });

  it("decodes a multi-byte character split between chunks", async () => {
    const bytes = new TextEncoder().encode('event: t\ndata: {"text":"café"}\n\n');
    const cut = bytes.length - 5;                     // inside "é" (2 bytes) region
    const body = new ReadableStream<Uint8Array>({
      start(c) { c.enqueue(bytes.slice(0, cut)); c.enqueue(bytes.slice(cut)); c.close(); },
    });
    const seen: string[] = [];
    await readSse(body, (e) => seen.push(JSON.parse(e.data).text));
    expect(seen).toEqual(["café"]);
  });
});
