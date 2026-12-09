import { describe, expect, it } from "vitest";
import { citedIds, splitCitations } from "../lib/citations";

describe("splitCitations", () => {
  it("splits text and a single citation", () => {
    expect(splitCitations("18 days [S1].")).toEqual([
      { kind: "text", text: "18 days " },
      { kind: "cite", ids: ["S1"], raw: "[S1]" },
      { kind: "text", text: "." },
    ]);
  });

  it("handles groups with commas or semicolons, spaces and lower case", () => {
    const cites = splitCitations("a [S1, S2] b [s3;S4] c [ S5 ]").filter((s) => s.kind === "cite");
    expect(cites.map((c) => (c.kind === "cite" ? c.ids : []))).toEqual([["S1", "S2"], ["S3", "S4"], ["S5"]]);
  });

  it("leaves an incomplete citation (still streaming) as text", () => {
    expect(splitCitations("18 days [S")).toEqual([{ kind: "text", text: "18 days [S" }]);
  });

  it("does not treat other brackets as citations", () => {
    expect(splitCitations("see [note] and [S] and [1]")).toEqual([{ kind: "text", text: "see [note] and [S] and [1]" }]);
  });

  it("keeps HTML-looking text as plain text", () => {
    expect(splitCitations("<img src=x onerror=alert(1)> [S1]")[0]).toEqual(
      { kind: "text", text: "<img src=x onerror=alert(1)> " });
  });
});

describe("citedIds", () => {
  it("lists ids in first-mention order without repeats", () => {
    expect(citedIds("x [S2] y [S1, S2] z [s1]")).toEqual(["S2", "S1"]);
  });
});
