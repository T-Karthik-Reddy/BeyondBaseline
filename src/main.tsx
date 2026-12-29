import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);

function collectPrecacheUrls(): string[] {
  const origin = window.location.origin;
  const baseUrls = [
    new URL('./', window.location.href).href,
    new URL('./index.html', window.location.href).href,
    new URL('./manifest.webmanifest', window.location.href).href,
    new URL('./favicon.svg', window.location.href).href,
  ];
  const assetUrls: string[] = [];
  if (typeof performance !== 'undefined' && typeof performance.getEntriesByType === 'function') {
    const entries = performance.getEntriesByType('resource');
    for (const entry of entries) {
      try {
        const u = new URL(entry.name);
        if (u.origin === origin && u.pathname.includes('/assets/')) {
          assetUrls.push(u.href);
        }
      } catch {
        // Ignore malformed resource URLs
      }
    }
  }
  return Array.from(new Set([...baseUrls, ...assetUrls]));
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
            urls: collectPrecacheUrls(),
          });
        }
      })
      .catch(() => {
        // Service worker registration is progressive; never break app startup
      });
  });
}
