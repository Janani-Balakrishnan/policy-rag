import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SampleChips, SAMPLES } from "../components/SampleChips";
import { SourcesPanel } from "../components/SourcesPanel";

const source = (n: number) => ({ id: `S${n}`, filename: `doc-${n}.pdf`, page: n, text: `Passage ${n}.` });
const FOUR = [1, 2, 3, 4].map(source);

function panel(cited: string[]) {
  render(<SourcesPanel turnId={1} sources={FOUR} cited={cited} highlight={null} heading="Q"
                       collapsible={false} open onToggle={() => undefined} />);
  // Each card's S number, in the order the cards appear on the page.
  return [...document.querySelectorAll(".source-card .source-id")].map((el) => el.textContent);
}

describe("sources panel grouping", () => {
  it("lists cited sources first, keeping their S numbers, then the rest under Also retrieved", () => {
    expect(panel(["S3", "S1"])).toEqual(["S1", "S3", "S2", "S4"]);
    const heading = screen.getByRole("heading", { name: "Also retrieved" });
    const [cited, also] = screen.getAllByRole("list");
    expect(within(cited!).getAllByRole("listitem").map((li) => li.id)).toEqual(["source-1-S1", "source-1-S3"]);
    expect(within(also!).getAllByRole("listitem").map((li) => li.className)).toEqual([
      expect.stringContaining("is-uncited"), expect.stringContaining("is-uncited")]);
    // The heading sits between the two groups.
    expect(cited!.compareDocumentPosition(heading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(heading.compareDocumentPosition(also!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("nothing cited yet (still streaming): one list in retrieval order, no Also heading", () => {
    expect(panel([])).toEqual(["S1", "S2", "S3", "S4"]);
    expect(screen.queryByRole("heading", { name: "Also retrieved" })).toBeNull();
    expect(screen.getAllByRole("list")).toHaveLength(1);
  });

  it("everything cited: one list, no Also heading", () => {
    expect(panel(["S1", "S2", "S3", "S4"])).toEqual(["S1", "S2", "S3", "S4"]);
    expect(screen.queryByRole("heading", { name: "Also retrieved" })).toBeNull();
  });
});

describe("sample chips", () => {
  it("the welcome card shows full labels; the compact row above the composer shows short ones", () => {
    const { unmount } = render(<SampleChips onPick={() => undefined} disabled={false} />);
    for (const s of SAMPLES) expect(screen.getByRole("button", { name: new RegExp(escape(s.label)) })).toBeTruthy();
    unmount();

    render(<SampleChips onPick={() => undefined} disabled={false} compact />);
    const names = screen.getAllByRole("button").map((b) => b.textContent);
    expect(names).toEqual(SAMPLES.map((s) => s.kind + s.short));     // kind is hidden by CSS only
    expect(screen.getByRole("button", { name: /PAN \(as HR\)/ })).toBeTruthy();   // role switch still announced
  });
});

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
