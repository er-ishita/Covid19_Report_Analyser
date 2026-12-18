import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// `base: './'` makes asset URLs relative, so the built site works from any
// path — e.g. GitHub Pages project sites (https://user.github.io/repo/) or
// a sub-directory on any static host.
export default defineConfig({
  plugins: [react()],
  base: './',
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
})
