import { describe, expect, it } from "vitest";

// Every source file, as text (Vite's ?raw import), so this guard needs no Node APIs.
const files = import.meta.glob(["../**/*.{ts,tsx}", "!../test/**"], {
  query: "?raw", import: "default", eager: true,
}) as Record<string, string>;

describe("no HTML injection anywhere in the app", () => {
  it("found the source files", () => {
    expect(Object.keys(files).length).toBeGreaterThan(10);
  });

  it.each(Object.entries(files))("%s uses no innerHTML / dangerouslySetInnerHTML / eval", (_, code) => {
    expect(code).not.toMatch(/dangerouslySetInnerHTML|\.innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function\(/);
  });

  it.each(Object.entries(files))("%s sets no inline style (the CSP forbids it)", (_, code) => {
    expect(code).not.toMatch(/\bstyle=\{/);
  });
});
