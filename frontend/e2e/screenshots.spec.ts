import { expect, test, type Page } from "@playwright/test";

// README screenshots from the REAL stack (playwright.screenshots.config.ts). Live Gemini
// calls: 3 answers (the dark shot reuses the light one; not-found questions only embed).
const OUT = "../docs";

async function answered(page: Page, n = 1) {
  await expect(page.locator(".turn").nth(n - 1).locator(".status-line")).toBeEmpty({ timeout: 60_000 });
}

test.describe.configure({ mode: "serial" });

test("light and dark: an answer with sources", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto("/");
  await page.getByRole("button", { name: /Annual leave days/ }).click();
  await answered(page);
  await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
  await page.getByRole("button", { name: /^S\d+:/ }).first().click();
  await page.getByText("How this answer was made").click();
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
  await page.getByRole("button", { name: /Salary band for grade G3/ }).click();
  await answered(page, 2);
  await expect(page.locator(".turn").nth(1).locator(".answer-text")).toHaveAttribute("aria-busy", "false");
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
  await page.getByRole("button", { name: /^S\d+:/ }).first().click();
  await page.locator(".turn").first().evaluate((el) => el.scrollIntoView({ block: "start" }));
  await page.screenshot({ path: `${OUT}/ui-mobile.png` });
});
