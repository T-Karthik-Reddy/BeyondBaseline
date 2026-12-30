import { registerHooks } from 'node:module';
import { parentPort, workerData } from 'node:worker_threads';

registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith('/pyodide.mjs') && specifier.startsWith('https:')) {
      return { url: new URL('./pyodide-shim.mjs', import.meta.url).href, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

globalThis.self = globalThis;
globalThis.postMessage = (message) => parentPort.postMessage(message);

// Browsers define private APIs on the prototypes of the worker scope. Copy that layout, so the
// test fails if the sandbox only hides the top level.
Object.defineProperty(Object.getPrototypeOf(globalThis), 'indexedDB', {
  configurable: true,
  get: () => ({ secret: 'token' }),
});

await import(workerData.url);
parentPort.on('message', (data) => globalThis.onmessage({ data }));
