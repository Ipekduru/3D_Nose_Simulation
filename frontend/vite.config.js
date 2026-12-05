import { defineConfig } from 'vite';

// /api istekleri arka uca (FastAPI, 8000) gider. host: true → aynı Wi-Fi'daki ekip de açabilir.
export default defineConfig({
  server: {
    host: true,
    proxy: { '/api': 'http://localhost:8000' },
  },
});
