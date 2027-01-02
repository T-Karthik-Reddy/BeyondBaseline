import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/inter/latin-700.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import '@fontsource/jetbrains-mono/latin-500.css';
import '@fontsource/jetbrains-mono/latin-600.css';
import './index.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);

async function collectPrecacheUrls(): Promise<string[]> {
  const res = await fetch('./offline-files.json', { cache: 'no-store' });
  const files = res.ok ? ((await res.json()) as string[]) : [];
  return ['./', './index.html', './theme.js', './manifest.webmanifest', './favicon.svg', ...files].map(
    (f) => new URL(f, window.location.href).href
  );
}

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('./sw.js', { scope: './' })
      .then(async (reg) => {
        // Respect data-saver mode: skip eager multi-MB background precaching on metered connections.
        const conn = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
        if (conn?.saveData) return;
        const readyReg = await navigator.serviceWorker.ready;
        const target = readyReg.active || reg.active || reg.installing || reg.waiting;
        if (!target) return;
        const runPrecache = async () => {
          target.postMessage({
            type: 'BB_PRECACHE_URLS',
            urls: await collectPrecacheUrls(),
          });
        };
        if ('requestIdleCallback' in window) {
          (window as Window & { requestIdleCallback: (cb: () => void, opts?: { timeout: number }) => void }).requestIdleCallback(
            () => void runPrecache(),
            { timeout: 4000 }
          );
        } else {
          setTimeout(() => void runPrecache(), 2500);
        }
      })
      .catch(() => {
        // Service worker registration is progressive; never break app startup
      });
  });
}
