import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';

const proxy = {
  '/api': { target: process.env.TAGLOOP_API_URL || 'http://127.0.0.1:4174' },
  '/health': { target: process.env.TAGLOOP_API_URL || 'http://127.0.0.1:4174' },
};

export default defineConfig({
  plugins: [vue()],
  server: { proxy },
  preview: { proxy },
  build: {
    assetsDir: 'assets',
    rollupOptions: { output: { entryFileNames: 'assets/app.js', assetFileNames: 'assets/[name][extname]' } },
  },
  test: { environment: 'jsdom', include: ['tests/**/*.test.js'], restoreMocks: true },
});
