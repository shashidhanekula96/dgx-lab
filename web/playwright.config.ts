import { defineConfig, devices } from '@playwright/test'

const apiPort = process.env.DGX_LAB_API_PORT || process.env.PORT || '8080'
const uiPort = process.env.DGX_LAB_UI_PORT || apiPort
const baseURL = process.env.PLAYWRIGHT_BASE_URL || `http://127.0.0.1:${uiPort}`
const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  timeout: 45_000,
  expect: { timeout: 15_000 },
  use: {
    baseURL,
    launchOptions: executablePath ? { executablePath } : undefined,
    trace: 'on-first-retry',
    viewport: { width: 1280, height: 800 },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  // PLAYWRIGHT_START_SERVER=1 (CI) starts the API + built UI from this checkout; otherwise start it yourself.
  webServer: process.env.PLAYWRIGHT_START_SERVER
    ? {
        command: `cd .. && uv run --frozen dgxlab-server --port ${apiPort}`,
        url: `http://127.0.0.1:${apiPort}/api/health`,
        reuseExistingServer: false,
        timeout: 120_000,
      }
    : undefined,
})
