import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    proxy: { '/api': {
      target: 'http://127.0.0.1:8502',
      changeOrigin: true,
      configure(proxy) {
        proxy.on('proxyReq', (upstream, request) => {
          if (request.headers.origin === 'http://' + request.headers.host) {
            upstream.setHeader('Origin', 'http://127.0.0.1:8502');
          }
        });
      },
    } },
  },
});
