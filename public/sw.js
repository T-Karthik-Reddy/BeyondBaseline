const SHELL_CACHE = 'beyondbaseline-shell-v1';
/** Keep in step with DEFAULT_PYODIDE_CDN in src/services/storage.ts. */
const PYODIDE_VERSION = 'v0.27.5';
const PYODIDE_CACHE = `beyondbaseline-pyodide-${PYODIDE_VERSION}`;
const KEEP_CACHES = new Set([SHELL_CACHE, PYODIDE_CACHE]);

const CORE_SHELL_URLS = [
  './',
  './index.html',
  './manifest.webmanifest',
  './favicon.svg',
  './theme.js',
];

function getScopeBasePath() {
  try {
    const scopeUrl = new URL(self.registration ? self.registration.scope : self.location.href);
    return scopeUrl.pathname.endsWith('/') ? scopeUrl.pathname : `${scopeUrl.pathname}/`;
  } catch {
    return '/';
  }
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then(async (cache) => {
      for (const rel of CORE_SHELL_URLS) {
        try {
          const abs = new URL(rel, self.registration ? self.registration.scope : self.location.href).href;
          await cache.add(abs);
        } catch {
          // Best-effort precache in case an entry is temporarily unavailable
        }
      }
    })
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => !KEEP_CACHES.has(k)).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

async function cacheFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response && response.ok) {
    cache.put(request, response.clone()).catch(() => {});
  }
  return response;
}

async function networkFirstIndex(request) {
  const cache = await caches.open(SHELL_CACHE);
  try {
    const response = await fetch(request);
    if (response && response.ok) {
      cache.put(request, response.clone()).catch(() => {});
    }
    return response;
  } catch {
    const cached = await cache.match(request);
    if (cached) return cached;
    const indexUrl = new URL('./index.html', self.registration ? self.registration.scope : self.location.href).href;
    const fallback = await cache.match(indexUrl);
    if (fallback) return fallback;
    return Response.error();
  }
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }

  // Never intercept authenticated requests or GitHub API / user-owned PAT traffic
  if (req.headers.has('authorization') || url.hostname === 'api.github.com') return;

  // Cache the pinned Pyodide CDN runtime & packages (numpy, pandas, scikit-learn, duckdb)
  if (
    url.hostname === 'cdn.jsdelivr.net' &&
    url.pathname.startsWith(`/pyodide/${PYODIDE_VERSION}/`)
  ) {
    event.respondWith(cacheFirst(req, PYODIDE_CACHE));
    return;
  }

  // Only handle same-origin assets & navigation beyond Pyodide CDN
  if (url.origin !== self.location.origin) return;

  const basePath = getScopeBasePath();
  const isLocalAsset = url.pathname.startsWith(`${basePath}assets/`);
  const isLocalDataset = url.pathname.startsWith(`${basePath}datasets/`);
  const isLocalPyodide = url.pathname.startsWith(`${basePath}pyodide/`);

  if (isLocalAsset || isLocalDataset) {
    event.respondWith(cacheFirst(req, SHELL_CACHE));
    return;
  }

  if (isLocalPyodide) {
    event.respondWith(cacheFirst(req, PYODIDE_CACHE));
    return;
  }

  if (
    req.mode === 'navigate' ||
    url.pathname === basePath ||
    url.pathname === `${basePath}index.html`
  ) {
    event.respondWith(networkFirstIndex(req));
    return;
  }

  if (
    url.pathname === `${basePath}manifest.webmanifest` ||
    url.pathname === `${basePath}favicon.svg` ||
    url.pathname === `${basePath}theme.js`
  ) {
    event.respondWith(cacheFirst(req, SHELL_CACHE));
  }
});

async function getCacheStatus() {
  const [shellCache, pyodideCache] = await Promise.all([
    caches.open(SHELL_CACHE),
    caches.open(PYODIDE_CACHE),
  ]);
  const [shellKeys, pyodideKeys] = await Promise.all([
    shellCache.keys(),
    pyodideCache.keys(),
  ]);
  return {
    shellCount: shellKeys.length,
    pyodideCount: pyodideKeys.length,
    ready: shellKeys.length > 0,
  };
}

async function precacheUrls(urls) {
  const cache = await caches.open(SHELL_CACHE);
  const scopeHref = self.registration ? self.registration.scope : self.location.href;
  const list = Array.isArray(urls) ? urls : [];
  for (const raw of list) {
    try {
      const resolved = new URL(String(raw), scopeHref);
      if (resolved.origin !== self.location.origin) continue;
      if (resolved.hostname === 'api.github.com') continue;
      const existing = await cache.match(resolved.href);
      if (!existing) {
        await cache.add(resolved.href);
      }
    } catch {
      // Skip individual failing URLs without aborting batch
    }
  }
  // Files from older releases are never requested again, so remove them.
  if (list.length > 0) {
    const wanted = new Set(list.map(String));
    for (const request of await cache.keys()) {
      if (new URL(request.url).pathname.includes('/assets/') && !wanted.has(request.url)) {
        await cache.delete(request);
      }
    }
  }
  return getCacheStatus();
}

self.addEventListener('message', (event) => {
  const data = event.data;
  if (!data || typeof data !== 'object') return;

  const reply = (payload) => {
    if (event.ports && event.ports[0]) {
      event.ports[0].postMessage(payload);
    } else if (event.source && typeof event.source.postMessage === 'function') {
      event.source.postMessage(payload);
    }
  };

  if (data.type === 'BB_PRECACHE_URLS') {
    event.waitUntil(
      precacheUrls(data.urls).then((status) => {
        reply({ type: 'BB_CACHE_STATUS', ...status });
      })
    );
  } else if (data.type === 'BB_CACHE_STATUS') {
    event.waitUntil(
      getCacheStatus().then((status) => {
        reply({ type: 'BB_CACHE_STATUS', ...status });
      })
    );
  }
});
