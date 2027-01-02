import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1',
    // 開発中は画面だけを Vite が配信し、解析は server.py に任せる
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
