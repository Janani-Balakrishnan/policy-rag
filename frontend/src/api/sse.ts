// Server-Sent Events over fetch(). The browser's EventSource only does GET without custom
// headers, and /ask/stream is a POST with X-User-Role, so the stream is parsed here.
//
// Format (https://html.spec.whatwg.org/multipage/server-sent-events.html): events are
// separated by a blank line; each line is "field: value". We use `event` and `data` (data
// may span several lines, joined with "\n"); lines starting with ":" are comments
// (keep-alives). A network chunk can end anywhere, even inside a line, so text is buffered
// until a full event has arrived.

export interface SseEvent {
  event: string;
  data: string;
}

/** Feed decoded text in, get complete events out. Pure: no I/O, easy to test. */
export class SseParser {
  private buffer = "";

  push(text: string): SseEvent[] {
    // CRLF and lone CR are also valid line endings.
    this.buffer += text;
    this.buffer = this.buffer.replace(/\r\n?/g, "\n");
    const events: SseEvent[] = [];
    let end: number;
    while ((end = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const parsed = parseBlock(block);
      if (parsed) events.push(parsed);
    }
    return events;
  }

  /** True if the stream stopped in the middle of an event. */
  get hasPartial(): boolean {
    return this.buffer.trim().length > 0;
  }
}

function parseBlock(block: string): SseEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length ? { event, data: data.join("\n") } : null;
}

/** Read a fetch() body to the end, calling onEvent for each complete event. */
export async function readSse(body: ReadableStream<Uint8Array>,
                              onEvent: (e: SseEvent) => void): Promise<{ partial: boolean }> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const e of parser.push(decoder.decode(value, { stream: true }))) onEvent(e);
  }
  for (const e of parser.push(decoder.decode())) onEvent(e);
  return { partial: parser.hasPartial };
}
