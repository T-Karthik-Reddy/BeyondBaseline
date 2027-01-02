/* Worker B: Isolated Hidden Grader (NEVER executes user code!). */

import { lockDownScope } from './sandbox.ts';

// Kept privately because the sandbox removes the global one before grading runs.
const send: (message: unknown) => void = self.postMessage.bind(self);
let locked = false;

interface PyodideInstance {
  loadPackage(packages: string | string[]): Promise<void>;
  runPythonAsync(code: string): Promise<unknown>;
  globals: {
    set(key: string, value: unknown): void;
  };
}

let pyodide: PyodideInstance | null = null;
let loadedIndexUrl = '';
const loadedPackages = new Set<string>();

interface GradeRequest {
  id: string;
  indexUrl: string;
  packages: string[];
  gradeCode: string;
  payloadJson: string;
  seed: number;
  refElapsedMs: number | null;
}

const PINNED_PYODIDE_ORIGIN = 'https://cdn.jsdelivr.net';
const PINNED_PYODIDE_PATH = '/pyodide/v0.27.5/full/';

function assertPinnedRuntimeBase(rawBase: string): string {
  const baseHref = typeof self !== 'undefined' && self.location?.href ? self.location.href : undefined;
  const selfOrigin = typeof self !== 'undefined' && self.location?.origin ? self.location.origin : undefined;
  let url: URL;
  try {
    url = baseHref ? new URL(rawBase, baseHref) : new URL(rawBase);
  } catch {
    throw new Error(`Invalid Pyodide runtime URL: ${rawBase}`);
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new Error(`Refusing unpinned Pyodide runtime URL: ${rawBase}`);
  }
  const normalizedPath = url.pathname.endsWith('/') ? url.pathname : `${url.pathname}/`;
  const isSameOrigin = Boolean(selfOrigin && url.origin === selfOrigin);
  const isPinnedCdn =
    url.origin === PINNED_PYODIDE_ORIGIN && normalizedPath === PINNED_PYODIDE_PATH;
  if (!isSameOrigin && !isPinnedCdn) {
    throw new Error(
      `Refusing unpinned Pyodide runtime URL "${rawBase}". Only same-origin paths or ${PINNED_PYODIDE_ORIGIN}${PINNED_PYODIDE_PATH} are allowed.`
    );
  }
  return url.href.endsWith('/') ? url.href : `${url.href}/`;
}

async function ensurePyodide(indexUrl: string, packages: string[]): Promise<PyodideInstance> {
  if (!pyodide || loadedIndexUrl !== indexUrl) {
    const cleanBase = assertPinnedRuntimeBase(indexUrl);
    const loaderUrl = `${cleanBase}pyodide.mjs`;
    console.info('[BeyondBaseline] Loading Pyodide runtime from:', loaderUrl);
    const mod = (await import(/* @vite-ignore */ loaderUrl)) as {
      loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
    };
    pyodide = await mod.loadPyodide({ indexURL: cleanBase });
    loadedIndexUrl = indexUrl;
    loadedPackages.clear();
  }
  const missing = packages.filter((p) => p && !loadedPackages.has(p));
  if (missing.length > 0) {
    if (locked) throw new Error('The grader sandbox is locked and cannot load more packages.');
    await pyodide.loadPackage(missing);
    for (const m of missing) loadedPackages.add(m);
  }
  return pyodide;
}

self.onmessage = async (event: MessageEvent<GradeRequest>) => {
  const req = event.data;
  try {
    const py = await ensurePyodide(req.indexUrl, req.packages);
    if (!locked) {
      lockDownScope(self);
      locked = true;
    }
    py.globals.set('__bb_grade_code__', req.gradeCode);
    py.globals.set('__bb_payload_json__', req.payloadJson);
    py.globals.set('__bb_seed__', req.seed);
    py.globals.set('__bb_ref_ms__', req.refElapsedMs);

    const raw = (await py.runPythonAsync(
      `import json, inspect, math

def _bb_revive_json(d):
    if '__bb_float__' in d and len(d) == 1:
        tag = d['__bb_float__']
        if tag == 'nan':
            return float('nan')
        if tag == 'inf':
            return float('inf')
        if tag == '-inf':
            return float('-inf')
    return d

def _bb_json_safe(obj):
    if hasattr(obj, 'item') and callable(obj.item):
        try:
            obj = obj.item()
        except Exception:
            pass
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): _bb_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_bb_json_safe(v) for v in obj]
    return obj

_ns = {}
exec(compile(__bb_grade_code__, 'grade.py', 'exec'), _ns)
_fn = _ns['grade']
_payload = json.loads(__bb_payload_json__, object_hook=_bb_revive_json)
if 'ref_elapsed_ms' in inspect.signature(_fn).parameters:
    _res = _fn(_payload, seed=int(__bb_seed__), ref_elapsed_ms=__bb_ref_ms__)
else:
    _res = _fn(_payload, seed=int(__bb_seed__))
json.dumps(_bb_json_safe(_res), allow_nan=False)`
    )) as string;
    send({ id: req.id, kind: 'result', result: JSON.parse(raw) });
  } catch (err) {
    send({
      id: req.id,
      kind: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
