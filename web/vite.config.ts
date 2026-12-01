import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  test: {
    // Otherwise Vitest also runs e2e/*.spec.ts, and a Playwright test fails outside Playwright.
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
