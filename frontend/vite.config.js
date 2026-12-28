import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    strictPort: true,
    // Dev: same-origin API. Use 127.0.0.1 (not localhost) — on Windows localhost can
    // resolve to ::1 (IPv6) while uvicorn listens on IPv4, which breaks the proxy.
    proxy: {
      '/api': { target: 'http://127.0.0.1:8081', changeOrigin: true },
    },
  },
})
