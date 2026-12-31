import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev` serves the page itself and passes /api to a running companion
export default defineConfig(({ mode }) => ({
  base: './',
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8787' } },
  // The sample version is one script, so it can be packed into a single file
  build: mode === 'demo' ? { rolldownOptions: { output: { codeSplitting: false } } } : {},
}))
