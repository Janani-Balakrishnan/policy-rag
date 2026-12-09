import { expect, test, type Locator, type Page } from "@playwright/test";

// README screenshots from the REAL stack (playwright.screenshots.config.ts). Live Gemini
// calls: 3 answers (the dark shot reuses the light one; not-found questions only embed).
// Each answered shot is checked to be a first-try main-model answer before it is saved.
const OUT = "../docs";

async function answered(page: Page, n = 1) {
  await expect(page.locator(".turn").nth(n - 1).locator(".status-line")).toBeEmpty({ timeout: 60_000 });
}

/**
 * Published screenshots must show the normal path: the main model answered on its first try.
 * A retry or fallback run (e.g. the main model timed out) fails here BEFORE anything is
 * written, so the old picture stays; wait and rerun later instead of publishing it.
 */
async function answeredByMainModel(turn: Locator) {
  const details = turn.locator("details.how-made");
  const wasOpen = await details.evaluate((d) => (d as HTMLDetailsElement).open);
  if (!wasOpen) await details.locator("summary").click();
  const calls = turn.getByRole("list", { name: "Model calls in order" }).getByRole("listitem");
  await expect(calls, "not a first-try main-model answer: rerun later, don't publish").toHaveCount(1);
  await expect(calls.first()).toContainText(/^\s*main\s*OK/);
  if (!wasOpen) await details.locator("summary").click();
}

const toBottom = (page: Page) =>
  page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));

test.describe.configure({ mode: "serial" });

test("light and dark: an answer with sources", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: /Annual leave days/ }).click();
  await answered(page);
  await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
  await page.getByRole("button", { name: /^S\d+:/ }).first().click();
  await page.getByText("How this answer was made").click();
  await answeredByMainModel(page.locator(".turn").first());
  await toBottom(page);                       // the end of the thread: timing bars visible
  await page.mouse.move(0, 0);
  await page.screenshot({ path: `${OUT}/ui-light.png` });

  // Same answer, dark theme via the header toggle (System -> Light -> Dark).
  await page.getByRole("button", { name: /^Theme:/ }).click();
  await page.getByRole("button", { name: /^Theme:/ }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.mouse.move(0, 0);
  await page.screenshot({ path: `${OUT}/ui-dark.png` });
});

test("not found", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: /Travel allowance/ }).click();
  await expect(page.getByRole("heading", { name: "Nothing relevant found" })).toBeVisible({ timeout: 60_000 });
  await page.getByText("How this answer was made").click();
  await toBottom(page);
  await page.mouse.move(0, 0);
  await page.screenshot({ path: `${OUT}/ui-not-found.png` });
});

test("employee vs HR: the G3 salary band", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 1120 });   // both answers in one shot
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: /Salary band for grade G3/ }).click();
  await expect(page.getByRole("heading", { name: "Nothing relevant found" })).toBeVisible({ timeout: 60_000 });
  await page.getByRole("radio", { name: "HR" }).check();
  await page.getByRole("button", { name: /Salary band G3/ }).click();
  await answered(page, 2);
  await expect(page.locator(".turn").nth(1).locator(".answer-text")).toHaveAttribute("aria-busy", "false");
  await answeredByMainModel(page.locator(".turn").nth(1));
  await expect(page.getByText("Switched to HR.")).toBeHidden({ timeout: 10_000 });
  await page.locator(".turn").first().evaluate((el) => el.scrollIntoView({ block: "start" }));
  await page.mouse.move(0, 0);
  await page.screenshot({ path: `${OUT}/ui-employee-vs-hr.png` });
});

test("mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: /Maternity leave/ }).click();
  await answered(page);
  await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
  await answeredByMainModel(page.locator(".turn").first());
  // Clicking a citation opens the sources and scrolls its card into view, above the composer.
  // S1 is the first card, so the answer stays in the picture above it.
  await page.getByRole("button", { name: /^S1:/ }).first().click();
  await page.screenshot({ path: `${OUT}/ui-mobile.png` });
});
