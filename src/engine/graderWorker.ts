/* Worker B: Isolated Hidden Grader (NEVER executes user code!). */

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

async function ensurePyodide(indexUrl: string, packages: string[]): Promise<PyodideInstance> {
  if (!pyodide || loadedIndexUrl !== indexUrl) {
    const cleanBase = indexUrl.endsWith('/') ? indexUrl : `${indexUrl}/`;
    const loaderUrl = `${cleanBase}pyodide.mjs`;
    const mod = (await import(/* @vite-ignore */ loaderUrl)) as {
      loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
    };
    pyodide = await mod.loadPyodide({ indexURL: cleanBase });
    loadedIndexUrl = indexUrl;
    loadedPackages.clear();
  }
  const missing = packages.filter((p) => p && !loadedPackages.has(p));
  if (missing.length > 0) {
    await pyodide.loadPackage(missing);
    for (const m of missing) loadedPackages.add(m);
  }
  return pyodide;
}

self.onmessage = async (event: MessageEvent<GradeRequest>) => {
  const req = event.data;
  try {
    const py = await ensurePyodide(req.indexUrl, req.packages);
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
    self.postMessage({ id: req.id, kind: 'result', result: JSON.parse(raw) });
  } catch (err) {
    self.postMessage({
      id: req.id,
      kind: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
