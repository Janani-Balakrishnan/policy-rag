import { expect, test, type Page } from "@playwright/test";

// Collect console errors (a CSP violation is reported there) and page errors.
function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

async function ask(page: Page, question: string) {
  await page.getByLabel("Your question").fill(question);
  await page.getByLabel("Your question").press("Enter");
}

test("loads under the strict CSP with no errors", async ({ page }) => {
  const errors = watchErrors(page);
  const response = await page.goto("/");
  expect(response!.headers()["content-security-policy"]).toContain("script-src 'self'");
  await expect(page.getByRole("heading", { name: "Nexora Policy Assistant" })).toBeVisible();
  await expect(page.getByText(/Each question is answered on its own/)).toBeVisible();
  expect(errors).toEqual([]);
});

test("asks, streams, and a citation highlights its source", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/");
  await ask(page, "How many annual leave days do I get?");
  await expect(page.getByText("Writing answer")).toBeVisible();
  const answer = page.locator(".answer-text");
  await expect(answer).toContainText("You get 24 annual leave days per year");
  await expect(answer).toHaveAttribute("aria-busy", "false");

  const aside = page.getByRole("complementary", { name: "Sources" });
  await expect(aside.locator(".source-card")).toHaveCount(5);
  await page.getByRole("button", { name: /^S1: leave-policy\.pdf, page 1/ }).first().click();
  const card = aside.locator("#source-1-S1");
  await expect(card).toHaveClass(/is-highlighted/);
  await expect(card).toBeFocused();

  await page.getByText("How this answer was made").click();
  await expect(page.getByRole("list", { name: "Model calls in order" })).toContainText("main");
  expect(errors).toEqual([]);
});

test("not found: the gate stops it and the model is not called", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Travel allowance/ }).click();
  await expect(page.getByRole("heading", { name: "Nothing relevant found" })).toBeVisible();
  await expect(page.getByText("the language model was not called")).toBeVisible();
});

test("busy 503: countdown from Retry-After, then Retry is enabled", async ({ page }) => {
  await page.goto("/");
  await ask(page, "busy annual leave");
  await expect(page.getByRole("heading", { name: "The model is busy" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Retry in [1-3] s/ })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Retry", exact: true })).toBeEnabled({ timeout: 6000 });
});

test("interrupted answer keeps the partial text", async ({ page }) => {
  await page.goto("/");
  await ask(page, "annual leave interrupt");
  await expect(page.getByRole("heading", { name: "Answer interrupted" })).toBeVisible();
  await expect(page.locator(".answer-text")).toContainText("You get 24 annual");
});

test("empty embedding: 502 explained", async ({ page }) => {
  await page.goto("/");
  await ask(page, "Hello there");
  await expect(page.getByRole("heading", { name: "Search could not run" })).toBeVisible();
});

test("uncited answer gets the warning badge", async ({ page }) => {
  await page.goto("/");
  await ask(page, "annual leave uncited");
  await expect(page.getByText(/No valid citations/)).toBeVisible();
});

test("G3 salary band: not found as Employee, answered as HR", async ({ page }) => {
  await page.goto("/");
  const chip = page.getByRole("button", { name: /Salary band for grade G3/ });
  await chip.click();
  await expect(page.getByRole("heading", { name: "Nothing relevant found" })).toBeVisible();

  await page.getByRole("radio", { name: "HR" }).check();
  await expect(page.getByText("Switched to HR.")).toBeVisible();
  await page.getByRole("button", { name: /Salary band for grade G3/ }).click();
  await expect(page.locator(".turn").nth(1).locator(".answer-text"))
    .toContainText("INR 9,00,000 to 12,00,000");
  await expect(page.locator(".turn").nth(1).getByText("asked as HR")).toBeVisible();
});

test("PAN chip switches to HR visibly before asking", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /PAN of employee NTPL-EMP-1132 \(as HR\)/ }).click();
  await expect(page.getByRole("radio", { name: "HR" })).toBeChecked();
  await expect(page.getByText("Switched to HR.")).toBeVisible();
  await expect(page.locator(".answer-text")).toContainText("not available");
  await expect(page.getByRole("complementary", { name: "Sources" })).toContainText("PAN: <PAN>");
});

test("document library shows only what the role may read", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Documents" }).click();
  const dialog = page.getByRole("dialog", { name: "Document library" });
  await expect(dialog.getByText("leave-policy.pdf")).toBeVisible();
  await expect(dialog.getByText("salary-bands.pdf")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();

  await page.getByRole("radio", { name: "HR" }).check();
  await page.getByRole("button", { name: "Documents" }).click();
  await expect(dialog.getByText("salary-bands.pdf")).toBeVisible();
});

test("mobile: sources are under the answer, collapsible", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByRole("complementary", { name: "Sources" })).toHaveCount(0);
  await ask(page, "How many annual leave days do I get?");
  await expect(page.locator(".answer-text")).toHaveAttribute("aria-busy", "false");
  const toggle = page.getByRole("button", { name: /Sources \(5\)/ });
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await page.getByRole("button", { name: /^S1:/ }).first().click();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator("#source-1-S1")).toBeFocused();
});
