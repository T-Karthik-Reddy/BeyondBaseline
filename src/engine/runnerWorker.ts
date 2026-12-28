/* Worker A: Untrusted User Code Sandbox (terminated on timeout or Stop). */

interface PyodideInstance {
  loadPackage(packages: string | string[]): Promise<void>;
  runPythonAsync(code: string): Promise<unknown>;
  FS: {
    mkdirTree(path: string): void;
    writeFile(path: string, data: string): void;
    readdir(path: string): string[];
    unlink(path: string): void;
    stat(path: string): { mode: number };
  };
  globals: {
    set(key: string, value: unknown): void;
  };
}

let pyodide: PyodideInstance | null = null;
let loadedIndexUrl = '';
const loadedPackages = new Set<string>();

type WorkerRequest =
  | { id: string; type: 'warmup'; indexUrl: string; packages: string[] }
  | {
      id: string;
      type: 'run';
      indexUrl: string;
      packages: string[];
      files: Record<string, string>;
      entryFile: string;
    }
  | {
      id: string;
      type: 'extract';
      indexUrl: string;
      packages: string[];
      files: Record<string, string>;
      extractCode: string;
      seed: number;
    }
  | {
      id: string;
      type: 'diagnosis';
      indexUrl: string;
      packages: string[];
      files: Record<string, string>;
      slug: string;
    };

function postStatus(id: string, phase: 'loading-runtime' | 'loading-packages' | 'running', detail: string) {
  self.postMessage({ id, kind: 'status', phase, detail });
}

async function ensurePyodide(id: string, indexUrl: string, packages: string[]): Promise<PyodideInstance> {
  if (!pyodide || loadedIndexUrl !== indexUrl) {
    postStatus(id, 'loading-runtime', 'Loading local Python (Pyodide WebAssembly)...');
    const cleanBase = indexUrl.endsWith('/') ? indexUrl : `${indexUrl}/`;
    const loaderUrl = `${cleanBase}pyodide.mjs`;
    // Dynamic ESM import works inside module workers
    const mod = (await import(/* @vite-ignore */ loaderUrl)) as {
      loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
    };
    pyodide = await mod.loadPyodide({ indexURL: cleanBase });
    loadedIndexUrl = indexUrl;
    loadedPackages.clear();
  }

  const missing = packages.filter((p) => p && !loadedPackages.has(p));
  if (missing.length > 0) {
    postStatus(id, 'loading-packages', `Loading packages: ${missing.join(', ')}...`);
    await pyodide.loadPackage(missing);
    for (const m of missing) loadedPackages.add(m);
  }
  return pyodide;
}

function resetWorkspaceFiles(py: PyodideInstance, files: Record<string, string>) {
  py.FS.mkdirTree('/workspace');
  // Remove previous files in /workspace (flat + simple subdirs)
  const cleanDir = (dir: string) => {
    for (const name of py.FS.readdir(dir)) {
      if (name === '.' || name === '..') continue;
      const full = `${dir}/${name}`;
      try {
        py.FS.unlink(full);
      } catch {
        // Ignore subdirectories that need recursive clearing
      }
    }
  };
  cleanDir('/workspace');

  for (const [relPath, content] of Object.entries(files)) {
    const clean = relPath.replace(/^\/+/, '');
    const fullPath = `/workspace/${clean}`;
    const lastSlash = fullPath.lastIndexOf('/');
    if (lastSlash > 0) {
      py.FS.mkdirTree(fullPath.slice(0, lastSlash));
    }
    py.FS.writeFile(fullPath, content);
  }
}

const RESET_SYS_SCRIPT = `
import io, os, sys, math, contextlib, traceback, json, importlib

def _bb_sanitize_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj):
            return {'__bb_float__': 'nan'}
        if math.isinf(obj):
            return {'__bb_float__': 'inf' if obj > 0 else '-inf'}
        return obj
    if isinstance(obj, dict):
        return {k: _bb_sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_bb_sanitize_json(v) for v in obj]
    return obj

os.chdir('/workspace')
if '/workspace' not in sys.path:
    sys.path.insert(0, '/workspace')
importlib.invalidate_caches()

# Drop previously imported workspace modules so edits take effect cleanly
_ws_files = set(os.listdir('/workspace'))
for _m in list(sys.modules.keys()):
    _mod = sys.modules.get(_m)
    _f = getattr(_mod, '__file__', '') or ''
    if _f.startswith('/workspace') or (_m + '.py') in _ws_files:
        sys.modules.pop(_m, None)
`;

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    const py = await ensurePyodide(req.id, req.indexUrl, req.packages);

    if (req.type === 'warmup') {
      self.postMessage({ id: req.id, kind: 'result', ok: true });
      return;
    }

    resetWorkspaceFiles(py, req.files);
    postStatus(req.id, 'running', req.type === 'diagnosis' ? 'Running diagnosis suite...' : 'Executing in Worker A sandbox...');

    if (req.type === 'run') {
      py.globals.set('__bb_entry__', req.entryFile);
      const t0 = performance.now();
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
_out = io.StringIO()
_err = io.StringIO()
_ok = True
with contextlib.redirect_stdout(_out), contextlib.redirect_stderr(_err):
    try:
        with open(__bb_entry__, 'r', encoding='utf-8') as _fh:
            _src = _fh.read()
        exec(compile(_src, __bb_entry__, 'exec'), {'__name__': '__main__'})
    except Exception:
        _ok = False
        traceback.print_exc()
json.dumps({'ok': _ok, 'stdout': _out.getvalue(), 'stderr': _err.getvalue()})`
      )) as string;
      const elapsedMs = performance.now() - t0;
      const parsed = JSON.parse(raw) as { ok: boolean; stdout: string; stderr: string };
      self.postMessage({ id: req.id, kind: 'result', ...parsed, elapsedMs });
      return;
    }

    if (req.type === 'extract') {
      const cleanedExtract = req.extractCode.replace(
        'if __name__ == "__main__":\n    print(json.dumps(run_extract()))',
        ''
      );
      py.globals.set('__bb_extract__', cleanedExtract);
      py.globals.set('__bb_seed__', req.seed);
      const t0 = performance.now();
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
_out = io.StringIO()
_err = io.StringIO()
_ok = True
_payload = None
with contextlib.redirect_stdout(_out), contextlib.redirect_stderr(_err):
    try:
        _ns = {}
        exec(compile(__bb_extract__, 'extract.py', 'exec'), _ns)
        _payload = _ns['run_extract'](seed=int(__bb_seed__))
    except Exception:
        _ok = False
        traceback.print_exc()
json.dumps({'ok': _ok, 'payload': _bb_sanitize_json(_payload), 'stdout': _out.getvalue(), 'stderr': _err.getvalue()}, allow_nan=False)`
      )) as string;
      const elapsedMs = performance.now() - t0;
      const parsed = JSON.parse(raw) as { ok: boolean; payload: unknown; stdout: string; stderr: string };
      self.postMessage({ id: req.id, kind: 'result', ...parsed, elapsedMs });
      return;
    }

    if (req.type === 'diagnosis') {
      py.globals.set('__bb_slug__', req.slug);
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
_ok = True
_error = ''
try:
    if __bb_slug__ == 'sim-target-leakage':
        import data_gen, features, splitter, pipeline, test_diagnosis
        test_diagnosis.check_pipeline(
            data_gen.build_dataset,
            splitter.split_train_test,
            pipeline.fit_and_evaluate,
            features.FEATURE_COLS,
        )
    elif __bb_slug__ == 'sim-rag-retrieval':
        from chunker import chunk_document
        from retriever import Retriever
        from cache import QueryCache
        import test_diagnosis
        test_diagnosis.check_rag(chunk_document, Retriever, QueryCache)
    else:
        raise ValueError(f'No diagnosis harness registered for {__bb_slug__}')
except Exception as _exc:
    _ok = False
    _error = str(_exc) or _exc.__class__.__name__
json.dumps({'ok': _ok, 'error': _error})`
      )) as string;
      const parsed = JSON.parse(raw) as { ok: boolean; error: string };
      self.postMessage({ id: req.id, kind: 'result', ...parsed });
    }
  } catch (err) {
    self.postMessage({
      id: req.id,
      kind: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
