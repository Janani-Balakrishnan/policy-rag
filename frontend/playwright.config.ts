import { defineConfig, devices } from "@playwright/test";

// End-to-end tests against the REAL API with fake embedder/reranker/LLM (tests/e2e_server.py),
// serving the production build (npm run build). No Gemini calls, no key needed.
// Needs the Compose database: docker compose up -d db.
// Relative to the repo root (webServer.cwd). Set E2E_PYTHON elsewhere (e.g. Linux CI).
const PYTHON = process.env.E2E_PYTHON ?? ".venv\\Scripts\\python.exe";
const PORT = 8765;

export default defineConfig({
  testDir: "e2e",
  testMatch: ["smoke.spec.ts", "a11y.spec.ts"],
  fullyParallel: false,
  workers: 1,                 // one server, one seeded database
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
  },
  webServer: {
    command: `"${PYTHON}" tests/e2e_server.py`,
    cwd: "..",
    url: `http://127.0.0.1:${PORT}/healthz`,
    reuseExistingServer: false,
    timeout: 60_000,
    stdout: "ignore",
    stderr: "pipe",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1360, height: 900 } } }],
});
