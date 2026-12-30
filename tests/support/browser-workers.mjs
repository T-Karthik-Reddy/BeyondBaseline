// Lets Node run the site's real worker code. Each browser Worker becomes a Node worker thread,
// and the Pyodide web address is answered by the same version from npm.
import { Worker as NodeWorker } from 'node:worker_threads';

const host = new URL('./worker-host.mjs', import.meta.url);

globalThis.Worker = class {
  onmessage = null;
  onerror = null;
  constructor(url) {
    this.thread = new NodeWorker(host, { workerData: { url: String(url) } });
    this.thread.on('message', (data) => this.onmessage?.({ data }));
    this.thread.on('error', (error) => this.onerror?.({ message: error.message }));
  }
  postMessage(data) {
    this.thread.postMessage(data);
  }
  terminate() {
    void this.thread.terminate();
  }
};
