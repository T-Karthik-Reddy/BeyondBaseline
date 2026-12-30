import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

/**
 * The page may only talk to itself and the GitHub API, so a script that slips past the
 * Markdown sanitizer cannot send the saved token elsewhere. The Python workers have their own
 * protection in src/engine/sandbox.ts. Production only: the dev server needs inline scripts.
 */
const CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data:",
  "font-src 'self' data:",
  "connect-src 'self' https://api.github.com",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join('; ');

function productionPage(): Plugin {
  return {
    name: 'beyondbaseline-production-page',
    apply: 'build',
    transformIndexHtml: () => [
      { tag: 'meta', attrs: { 'http-equiv': 'Content-Security-Policy', content: CSP }, injectTo: 'head-prepend' },
      { tag: 'meta', attrs: { name: 'referrer', content: 'no-referrer' }, injectTo: 'head-prepend' },
    ],
    // Problems and the editor load on demand, so offline mode needs the full list of files.
    generateBundle(_options, bundle) {
      const files = Object.keys(bundle).filter((f) => f.startsWith('assets/'));
      this.emitFile({ type: 'asset', fileName: 'offline-files.json', source: JSON.stringify(files) });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss(), productionPage()],
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    // The editor is about 3 MB and loads only when a problem is opened.
    chunkSizeWarningLimit: 4000,
  },
  optimizeDeps: {
    include: ['monaco-editor/editor/editor.api.js', 'monaco-editor/features/register.all.js'],
  },
});
