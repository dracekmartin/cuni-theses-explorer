import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The page sends its requests to the server that delivered it, as in a deployment, and the
// API sends no CORS headers. The browser tests therefore set this to the API that they start,
// and the preview server forwards the requests for /v1 there.
const apiUrl = process.env.PREVIEW_API_URL;

export default defineConfig({
  plugins: [react()],
  preview: { proxy: apiUrl === undefined ? {} : { "/v1": apiUrl } },
  test: {
    // Otherwise Vitest also runs e2e/*.spec.ts, and a Playwright test fails outside Playwright.
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
