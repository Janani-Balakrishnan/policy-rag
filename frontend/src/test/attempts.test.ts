import { describe, expect, it } from "vitest";
import { describeGate, describeStatus, parseAttempts, stageRows } from "../lib/attempts";

describe("parseAttempts", () => {
  it("returns nothing when the model was not called", () => {
    expect(parseAttempts("-")).toEqual([]);
    expect(parseAttempts(null)).toEqual([]);
  });

  it("parses the main -> retry -> fallback chain", () => {
    const a = parseAttempts("main:timeout:6001ms,retry:503:420ms,fallback:200:3800ms");
    expect(a.map((x) => [x.label, x.status, x.ms, x.ok])).toEqual([
      ["main", "timeout", 6001, false], ["retry", "503", 420, false], ["fallback", "200", 3800, true]]);
    expect(a.map(describeStatus)).toEqual(["timed out", "HTTP 503", "OK"]);
  });

  it("handles skipped attempts, which have no time", () => {
    const [skipped] = parseAttempts("fallback:skipped_no_time");
    expect(skipped).toMatchObject({ label: "fallback", ms: null, ok: false });
    expect(describeStatus(skipped!)).toBe("skipped");
  });
});

describe("stageRows", () => {
  it("keeps a fixed order and scales bars to the slowest stage", () => {
    const rows = stageRows({ llm: 2000, embed: 100, rerank: 500 });
    expect(rows.map((r) => r.key)).toEqual(["embed", "rerank", "llm"]);
    expect(rows.map((r) => r.fraction)).toEqual([0.05, 0.25, 1]);
  });
});

describe("describeGate", () => {
  it("explains each gate decision", () => {
    expect(describeGate("both_failed")).toMatch(/not called/);
    expect(describeGate("rerank")).toMatch(/reranker/);
  });
});
