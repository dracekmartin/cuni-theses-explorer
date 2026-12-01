import { defineConfig, devices } from "@playwright/test";

const port = 4173;

export default defineConfig({
  testDir: "e2e",
  forbidOnly: Boolean(process.env.CI),
  use: { baseURL: `http://localhost:${String(port)}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    // The tests run against the production build, which no other step of CI makes.
    command: `npm run build && npm run preview -- --port ${String(port)}`,
    port,
    // A server left from an earlier run could deliver an older build.
    reuseExistingServer: false,
  },
});
