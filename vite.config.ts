import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import electron from 'vite-plugin-electron'
import renderer from 'vite-plugin-electron-renderer'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    electron([
      {
        entry: 'electron/main.ts',
        vite: {
          build: {
            outDir: 'dist-electron',
            rollupOptions: {
              external: ['dockerode'],
            },
          },
        },
      },
      {
        entry: 'electron/preload.ts',
        onstart(args) { args.reload() },
      },
    ]),
    renderer(),
  ],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    // Vite does not read .gitignore. Keep ML environments and generated data
    // out of chokidar so a local Python installation cannot exhaust inotify.
    watch: {
      ignored: [
        '**/.venv*',
        '**/.lab/**',
        '**/.jepa/**',
        '**/.jepa-evals/**',
        '**/.trash/**',
        '**/environment-runtimes/**',
        '**/environment-assets/**',
        '**/venv',
        '**/env',
        '**/ENV',
        '**/__pycache__',
        '**/.cache',
        '**/.downloads',
        '**/.pytest_cache',
        '**/*unsloth_compiled*',
        '**/release',
        '**/dist-electron',
        '**/models-at-home/models',
        '**/models-at-home/datasets',
        '**/models-at-home/out',
        '**/models-at-home/outputs',
        '**/models-at-home/checkpoints',
        '**/models-at-home/.runs',
        '**/wandb',
        '**/mlruns',
      ],
    },
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
})
