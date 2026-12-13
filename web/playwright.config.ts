import { defineConfig, devices } from "@playwright/test";

const port = 4173;
const apiUrl = "http://127.0.0.1:8090";

export default defineConfig({
  testDir: "e2e",
  forbidOnly: Boolean(process.env.CI),
  use: { baseURL: `http://localhost:${String(port)}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      name: "API",
      // The API over the synthetic corpus in test-db, with the fake models. CI installs
      // explorer-api without the groups dev and experiments, and uv run without --no-sync
      // would install them.
      command: `uv run --no-sync python apps/explorer-api/tests/e2e_api.py --port ${new URL(apiUrl).port}`,
      cwd: "..",
      url: `${apiUrl}/openapi.json`,
      // The launcher creates its database and fills it first, which takes long on a busy machine.
      timeout: 90_000,
      // The launcher drops its database after SIGTERM. Without it Playwright kills the
      // launcher, as it always does on Windows, and the database stays in test-db until the
      // container stops.
      gracefulShutdown: { signal: "SIGTERM", timeout: 10_000 },
    },
    {
      name: "UI",
      // The tests run against the production build, which no other step of CI makes.
      command: `npm run build && npm run preview -- --port ${String(port)}`,
      port,
      env: { PREVIEW_API_URL: apiUrl },
      // A server left from an earlier run could deliver an older build.
      reuseExistingServer: false,
    },
  ],
});
