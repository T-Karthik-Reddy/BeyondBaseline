import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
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
        const readyReg = await navigator.serviceWorker.ready;
        const target = readyReg.active || reg.active || reg.installing || reg.waiting;
        if (target) {
          target.postMessage({
            type: 'BB_PRECACHE_URLS',
            urls: await collectPrecacheUrls(),
          });
        }
      })
      .catch(() => {
        // Service worker registration is progressive; never break app startup
      });
  });
}
