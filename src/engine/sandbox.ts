/**
 * Python running in Pyodide can reach every JavaScript global of its worker through `import js`.
 * A worker shares the site's origin, so without this step submitted code could open IndexedDB,
 * read the saved GitHub token and send it anywhere.
 *
 * lockDownScope removes those globals for good. It runs after the runtime and packages have
 * loaded and before any user code. A locked worker cannot load more packages; the engine
 * starts a fresh worker when it needs different ones.
 *
 * What this does not stop: a script that uses a dynamic import() can still request a URL, but
 * it has no access to anything private to put in it.
 */
const BLOCKED = [
  // Stored data
  'indexedDB', 'caches', 'cookieStore', 'localStorage', 'sessionStorage',
  'IDBFactory', 'IDBDatabase', 'IDBOpenDBRequest', 'CacheStorage', 'StorageManager',
  // Network & request constructors
  'fetch', 'Request', 'Response', 'Headers', 'XMLHttpRequest', 'WebSocket', 'WebSocketStream',
  'EventSource', 'WebTransport', 'RTCPeerConnection', 'importScripts', 'FontFace', 'fonts',
  // Fresh scopes and other tabs, which would undo the two groups above
  'Worker', 'SharedWorker', 'BroadcastChannel', 'ServiceWorkerContainer', 'clients',
  // Prevent submitted code from subscribing to or forging later worker requests
  'addEventListener', 'removeEventListener', 'dispatchEvent',
  // Forged replies to the page or silently killing the worker
  'postMessage', 'close',
  // File pickers and device access
  'navigator', 'showOpenFilePicker', 'showSaveFilePicker', 'showDirectoryPicker',
  'webkitRequestFileSystem', 'webkitRequestFileSystemSync',
  'webkitResolveLocalFileSystemURL', 'webkitResolveLocalFileSystemSyncURL', 'Notification',
] as const;

export function lockDownScope(scope: object): void {
  for (const name of BLOCKED) {
    // The real definitions sit on the prototypes, so covering only the top object is not enough.
    for (let target: object | null = scope; target && target !== Object.prototype; target = Object.getPrototypeOf(target)) {
      if (Object.prototype.hasOwnProperty.call(target, name)) {
        Reflect.deleteProperty(target, name);
      }
    }
    // Some Python packages read navigator.userAgent, so leave a harmless stand-in.
    const value = name === 'navigator' ? Object.freeze({ userAgent: 'BeyondBaseline', hardwareConcurrency: 1 }) : undefined;
    Object.defineProperty(scope, name, { value, writable: false, configurable: false, enumerable: false });
  }

  const leaks = BLOCKED.filter((name) => {
    if (name === 'navigator') return 'storage' in (scope as { navigator: object }).navigator;
    for (let target: object | null = scope; target; target = Object.getPrototypeOf(target)) {
      const own = Object.getOwnPropertyDescriptor(target, name);
      if (own && (own.get || own.value !== undefined)) return true;
    }
    return false;
  });
  if (leaks.length > 0) {
    // Refuse to run rather than run without protection.
    throw new Error(`This browser could not secure the Python sandbox (${leaks.join(', ')}).`);
  }
}
