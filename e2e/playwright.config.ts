import { defineConfig, devices } from "@playwright/test";

/**
 * Browser end-to-end tests against the real stack: the FastAPI backend (demo LLM, retrieval
 * emotion classifier, TF-IDF retriever) serving the production build of the React frontend.
 * Build the frontend first: `cd ../frontend && npm run build`.
 */
const PY = process.env.PYTHON ?? "python";

export default defineConfig({
  testDir: "./tests",
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: "http://127.0.0.1:8123", trace: "retain-on-failure" },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } }, testIgnore: /mobile\.spec\.ts/ },
    { name: "mobile", use: { ...devices["Pixel 7"] }, testMatch: /mobile\.spec\.ts/ },
  ],
  webServer: {
    command: `${PY} -m uvicorn app.main:app --host 127.0.0.1 --port 8123`,
    cwd: "../backend",
    url: "http://127.0.0.1:8123/api/health",
    reuseExistingServer: !process.env.CI,
    env: { GEMINI_API_KEY: "", ELEVENLABS_API_KEY: "", TTS_ENABLED: "false", RETRIEVER: "tfidf", EMOTION_MODEL_DIR: "/nonexistent" },
    timeout: 60_000,
  },
});
