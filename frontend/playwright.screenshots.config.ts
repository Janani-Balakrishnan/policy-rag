import { defineConfig, devices } from "@playwright/test";

// README screenshots against a REAL running stack (docker compose up, PDFs ingested), so
// the pictures show real answers. Uses live Gemini calls (about 8): run it on purpose only.
//   $env:SCREENSHOT_URL = "http://127.0.0.1:8000"; npm run screenshots
export default defineConfig({
  testDir: "e2e",
  testMatch: ["screenshots.spec.ts"],
  workers: 1,
  retries: 0,
  timeout: 120_000,
  reporter: [["list"]],
  use: {
    baseURL: process.env.SCREENSHOT_URL ?? "http://127.0.0.1:8000",
    ...devices["Desktop Chrome"],
    viewport: { width: 1360, height: 860 },
    deviceScaleFactor: 1,
  },
});
