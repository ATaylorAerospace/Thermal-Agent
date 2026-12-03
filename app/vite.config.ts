import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// The Python API (uvicorn src.api:app --port 8500) owns /api. Port 8500 is
// used because 8000 is the default for the local OpenAI-compatible model
// endpoint in config/agent_config.yaml.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8500',
    },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
