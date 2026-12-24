import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { packScene } from './scripts/packScene';

export default defineConfig({
  // Serve the same build at a domain root or in a GitHub Pages project directory.
  base: './',
  plugins: [react(), tailwindcss(), packScene()],
  server: {
    port: 5173,
    host: true,
  },
  assetsInclude: ['**/*.wgsl', '**/*.f32', '**/*.rg32f', '**/*.rgba8', '**/*.bin'],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/react') || id.includes('node_modules/react-dom')) {
            return 'vendor-react';
          }
          if (id.includes('node_modules/lucide-react')) {
            return 'vendor-icons';
          }
          if (id.includes('node_modules/gl-matrix')) {
            return 'vendor-math';
          }
          return undefined;
        },
      },
    },
  },
});
