/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API (FastAPI) serves the built app at /. In development, `npm run dev` serves the app
// on :5173 and forwards the API paths to the API on :8000 (docker compose up -d).
const API = process.env.API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    // Hashed files go to dist/static/, served by FastAPI at /static/ with a one-year cache.
    assetsDir: "static",
    // Never inline assets as data: URLs (the CSP allows only same-origin files).
    assetsInlineLimit: 0,
    sourcemap: false,
  },
  server: {
    proxy: {
      "/ask": API,
      "/documents": API,
      "/feedback": API,
      "/readyz": API,
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    restoreMocks: true,
  },
});
