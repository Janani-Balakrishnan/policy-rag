import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// Automated accessibility check (axe-core, WCAG 2.1 A/AA rules) on the main screens, in
// both themes. Fails on serious or critical issues. Automated checks catch roughly a third
// of real problems; keyboard and screen-reader behaviour is also covered by the specs.
async function seriousIssues(page: Page) {
  const result = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  return result.violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => `${v.impact}: ${v.id} (${v.help}) at ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
}

for (const scheme of ["light", "dark"] as const) {
  test.describe(`${scheme} theme`, () => {
    test.beforeEach(async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
      await page.goto("/");
    });

    test("empty screen", async ({ page }) => {
      expect(await seriousIssues(page)).toEqual([]);
    });

    test("answer with sources and the how-it-was-made panel", async ({ page }) => {
      await page.getByRole("button", { name: /Annual leave days/ }).click();
      await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
      await page.getByText("How this answer was made").click();
      await page.getByRole("button", { name: /^S1:/ }).first().click();
      expect(await seriousIssues(page)).toEqual([]);
    });

    test("not-found, busy and warning states", async ({ page }) => {
      await page.getByRole("button", { name: /Travel allowance/ }).click();
      await expect(page.getByRole("heading", { name: "Nothing relevant found" })).toBeVisible();
      await page.getByLabel("Your question").fill("busy annual leave");
      await page.getByLabel("Your question").press("Enter");
      await expect(page.getByRole("heading", { name: "The model is busy" })).toBeVisible();
      await page.getByLabel("Your question").fill("annual leave uncited");
      await page.getByLabel("Your question").press("Enter");
      await expect(page.getByText(/No valid citations/)).toBeVisible();
      expect(await seriousIssues(page)).toEqual([]);
    });

    test("document library", async ({ page }) => {
      await page.getByRole("button", { name: "Documents" }).click();
      await expect(page.getByRole("dialog").getByText("leave-policy.pdf")).toBeVisible();
      expect(await seriousIssues(page)).toEqual([]);
    });

    test("mobile layout", async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.getByRole("button", { name: /Annual leave days/ }).click();
      await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
      await page.getByRole("button", { name: /Sources \(5\)/ }).click();
      expect(await seriousIssues(page)).toEqual([]);
    });
  });
}
