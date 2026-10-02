import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/e2e",
  fullyParallel: false,
  workers: 1,
  timeout: 40000,
  use: {
    baseURL: process.env.DASHBOARD_URL || "http://127.0.0.1:5173",
    channel: process.platform === "win32" ? "msedge" : undefined,
    viewport: { width: 1440, height: 1000 },
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run dev -- --port 5173",
    url: process.env.DASHBOARD_URL || "http://127.0.0.1:5173",
    reuseExistingServer: !process.env.CI,
  },
});
