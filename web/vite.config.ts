import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const apiPort = Number(process.env.DGX_LAB_API_PORT || process.env.PORT || 8080)
const uiPort = Number(process.env.DGX_LAB_UI_PORT || 5173)

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: uiPort,
    strictPort: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${apiPort}`,
        changeOrigin: false,
      },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: uiPort,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
