/* Worker A: Untrusted User Code Sandbox (terminated on timeout or Stop). */

import { lockDownScope } from './sandbox.ts';

// Kept privately because the sandbox removes the global one before user code runs.
const send: (message: unknown) => void = self.postMessage.bind(self);
let locked = false;

interface PyodideInstance {
  loadPackage(packages: string | string[]): Promise<void>;
  runPythonAsync(code: string): Promise<unknown>;
  FS: {
    mkdirTree(path: string): void;
    writeFile(path: string, data: string): void;
    readdir(path: string): string[];
    unlink(path: string): void;
    rmdir(path: string): void;
    stat(path: string): { mode: number };
    isDir?: (mode: number) => boolean;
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
    }
  | {
      id: string;
      type: 'preview_data';
      indexUrl: string;
      packages: string[];
      files: Record<string, string>;
      sampleCode?: string;
      seed?: number;
      columns?: string[];
    };

function postStatus(
  id: string,
  phase: 'loading-runtime' | 'loading-packages' | 'running',
  detail: string
) {
  send({ id, kind: 'status', phase, detail });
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

async function ensurePyodide(
  id: string,
  indexUrl: string,
  packages: string[]
): Promise<PyodideInstance> {
  if (!pyodide || loadedIndexUrl !== indexUrl) {
    postStatus(id, 'loading-runtime', 'Loading local Python (Pyodide WebAssembly)...');
    const cleanBase = assertPinnedRuntimeBase(indexUrl);
    const loaderUrl = `${cleanBase}pyodide.mjs`;
    console.info('[BeyondBaseline] Loading Pyodide runtime from:', loaderUrl);
    let mod: { loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance> };
    try {
      // Dynamic ESM import works inside module workers
      mod = (await import(/* @vite-ignore */ loaderUrl)) as {
        loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
      };
    } catch {
      throw new Error(
        'You are offline and the Python runtime was never downloaded. Connect once while online to cache it.'
      );
    }
    pyodide = await mod.loadPyodide({ indexURL: cleanBase });
    loadedIndexUrl = indexUrl;
    loadedPackages.clear();
  }

  const missing = packages.filter((p) => p && !loadedPackages.has(p));
  if (missing.length > 0) {
    if (locked) throw new Error('The sandbox is locked and cannot load more packages.');
    postStatus(id, 'loading-packages', `Loading packages: ${missing.join(', ')}...`);
    await pyodide.loadPackage(missing);
    for (const m of missing) loadedPackages.add(m);
  }
  return pyodide;
}

function isDirMode(py: PyodideInstance, mode: number): boolean {
  if (typeof py.FS.isDir === 'function') {
    return py.FS.isDir(mode);
  }
  return (mode & 0o170000) === 0o040000;
}

const STDLIB_SHADOW_BLOCK = new Set([
  'json.py', 'sys.py', 'os.py', 'io.py', 'math.py', 'traceback.py',
  'contextlib.py', 'inspect.py', 'importlib.py', 'types.py', 'functools.py',
  'numpy.py', 'pandas.py', 'scipy.py', 'sklearn.py', 'sqlite3.py',
]);

function getWasmHeapMb(py: PyodideInstance | null): number | undefined {
  const heapLen = (py as unknown as { _module?: { HEAP8?: { length?: number } } } | null)?._module?.HEAP8?.length;
  return typeof heapLen === 'number' && Number.isFinite(heapLen)
    ? Math.round((heapLen / (1024 * 1024)) * 10) / 10
    : undefined;
}

function resetWorkspaceFiles(py: PyodideInstance, files: Record<string, string>) {
  py.FS.mkdirTree('/workspace');

  const cleanDir = (dir: string) => {
    for (const name of py.FS.readdir(dir)) {
      if (name === '.' || name === '..') continue;
      const full = `${dir}/${name}`;
      try {
        const st = py.FS.stat(full);
        if (isDirMode(py, st.mode)) {
          cleanDir(full);
          py.FS.rmdir(full);
        } else {
          py.FS.unlink(full);
        }
      } catch {
        // Best-effort cleanup if entry vanished
      }
    }
  };
  cleanDir('/workspace');

  for (const [relPath, content] of Object.entries(files)) {
    const clean = relPath.replace(/^\/+/, '');
    if (!clean || clean.split('/').some((seg) => seg === '..' || seg === '.')) continue;
    const base = clean.split('/').pop() || '';
    if (STDLIB_SHADOW_BLOCK.has(base)) {
      throw new Error(`Filename "${base}" is not allowed because it shadows a Python/ML standard module.`);
    }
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

_BB_MAX_OUTPUT = 65536

class _CappedWriter(io.StringIO):
    def __init__(self, limit=_BB_MAX_OUTPUT):
        super().__init__()
        self._limit = limit
        self._written = 0
        self.truncated = False
    def write(self, s):
        if self._written >= self._limit:
            self.truncated = True
            return len(s)
        rem = self._limit - self._written
        if len(s) > rem:
            super().write(s[:rem])
            self._written = self._limit
            self.truncated = True
        else:
            super().write(s)
            self._written += len(s)
        return len(s)
    def getvalue_capped(self):
        v = super().getvalue()
        return v + ('\\n...[output truncated at 64 KB]' if self.truncated else '')

def _bb_sanitize_json(obj):
    # Extract functions are user-controlled and can return arbitrarily large values. Bound
    # traversal and estimated JSON size before cloning results to the page and grader.
    budget = [0, 0]
    return _bb_sanitize_json_bounded(obj, budget)

def _bb_sanitize_json_bounded(obj, budget, depth=0):
    if depth > 32:
        raise ValueError('Result payload nesting exceeds 32 levels.')
    budget[0] += 1
    if budget[0] > 50000:
        raise ValueError('Result payload exceeds the 50,000-value limit.')
    if hasattr(obj, 'item') and callable(obj.item):
        try:
            obj = obj.item()
        except Exception:
            pass
    if isinstance(obj, str):
        budget[1] += len(obj) * 12
        if budget[1] > 1500000:
            raise ValueError('Result payload exceeds the 1.5 MB text limit.')
        return obj
    if isinstance(obj, int) and not isinstance(obj, bool) and obj.bit_length() > 64:
        raise ValueError('Result payload contains an integer larger than 64 bits.')
    if isinstance(obj, float):
        if math.isnan(obj):
            return {'__bb_float__': 'nan'}
        if math.isinf(obj):
            return {'__bb_float__': 'inf' if obj > 0 else '-inf'}
        return obj
    if isinstance(obj, dict):
        if len(obj) > 50000:
            raise ValueError('Result payload exceeds the 50,000-value limit.')
        out = {}
        for k, v in obj.items():
            budget[1] += len(str(k)) * 12
            if budget[1] > 1500000:
                raise ValueError('Result payload exceeds the 1.5 MB text limit.')
            out[k] = _bb_sanitize_json_bounded(v, budget, depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        if len(obj) > 50000:
            raise ValueError('Result payload exceeds the 50,000-value limit.')
        return [_bb_sanitize_json_bounded(v, budget, depth + 1) for v in obj]
    return obj

os.chdir('/workspace')
if '/workspace' not in sys.path:
    sys.path.insert(0, '/workspace')
importlib.invalidate_caches()

# Drop previously imported workspace modules (including nested packages) so edits take effect cleanly
_ws_entries = set(os.listdir('/workspace'))
_ws_tops = {e[:-3] if e.endswith('.py') else e for e in _ws_entries}
for _m in list(sys.modules.keys()):
    _mod = sys.modules.get(_m)
    _f = getattr(_mod, '__file__', '') or ''
    _top = _m.split('.', 1)[0]
    if _f.startswith('/workspace') or _top in _ws_tops:
        sys.modules.pop(_m, None)
`;

const PREVIEW_DATA_SCRIPT = `
def _bb_safe_val(v):
    if v is None:
        return None
    if hasattr(v, 'item'):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, 6)
    if isinstance(v, (int, str, bool)):
        return v
    return str(v)

def _bb_extract_preview_from_obj(obj, hint_cols=None, note_msg=''):
    import csv
    cols = []
    dtypes = {}
    rows = []
    shape = [0, 0]
    missing_pct = {}
    class_balance = None

    # Pandas DataFrame
    if hasattr(obj, 'to_dict') and hasattr(obj, 'columns') and hasattr(obj, 'dtypes') and hasattr(obj, 'shape'):
        df = obj
        cols = [str(c) for c in list(df.columns)]
        shape = [int(df.shape[0]), int(df.shape[1])]
        for c in df.columns:
            cs = str(c)
            dtypes[cs] = str(df[c].dtype)
            miss = float(df[c].isna().mean() * 100.0) if len(df) > 0 else 0.0
            missing_pct[cs] = round(miss, 2)
        sample_df = df.head(15)
        for rec in sample_df.to_dict(orient='records'):
            rows.append({str(k): _bb_safe_val(v) for k, v in rec.items()})
        for target_col in ('target', 'label', 'y', 'churned', 'fraud', 'is_fraud', 'class'):
            if target_col in df.columns and len(df) > 0:
                vc = df[target_col].value_counts(dropna=False).head(10)
                class_balance = {str(k): int(v) for k, v in vc.items()}
                break
        return {
            'ok': True,
            'columns': cols,
            'dtypes': dtypes,
            'rows': rows,
            'shape': shape,
            'missingPct': missing_pct,
            'classBalance': class_balance,
            'note': note_msg or None,
        }

    # Tuple/dict wrapper like (X, y) or {'df': df} or {'X': X, 'y': y}
    if isinstance(obj, dict):
        for key in ('df', 'data', 'frame', 'train_df', 'dataset'):
            if key in obj:
                return _bb_extract_preview_from_obj(obj[key], hint_cols=hint_cols, note_msg=note_msg)
        if 'rows' in obj and isinstance(obj['rows'], list):
            return _bb_extract_preview_from_obj(obj['rows'], hint_cols=obj.get('columns') or hint_cols, note_msg=note_msg)
        if 'X' in obj:
            X = obj['X']
            y = obj.get('y')
            return _bb_extract_preview_from_obj((X, y) if y is not None else X, hint_cols=hint_cols, note_msg=note_msg)

    if isinstance(obj, tuple) and len(obj) == 2 and hasattr(obj[0], 'shape'):
        X, y = obj
        try:
            import numpy as np
            X_arr = np.asarray(X)
            y_arr = np.asarray(y).reshape(-1)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            if X_arr.ndim == 2 and len(y_arr) == X_arr.shape[0]:
                n_rows, n_cols = int(X_arr.shape[0]), int(X_arr.shape[1])
                feat_cols = list(hint_cols[:n_cols]) if hint_cols and len(hint_cols) >= n_cols else [f'f{i}' for i in range(n_cols)]
                cols = feat_cols + ['target']
                shape = [n_rows, len(cols)]
                for c in feat_cols:
                    dtypes[c] = str(X_arr.dtype)
                    missing_pct[c] = 0.0
                dtypes['target'] = str(y_arr.dtype)
                missing_pct['target'] = 0.0
                if np.issubdtype(X_arr.dtype, np.floating):
                    for idx, c in enumerate(feat_cols):
                        missing_pct[c] = round(float(np.isnan(X_arr[:, idx]).mean() * 100.0), 2)
                for r_i in range(min(15, n_rows)):
                    rec = {feat_cols[c_i]: _bb_safe_val(X_arr[r_i, c_i]) for c_i in range(n_cols)}
                    rec['target'] = _bb_safe_val(y_arr[r_i])
                    rows.append(rec)
                uniq, cnts = np.unique(y_arr, return_counts=True)
                if len(uniq) <= 12:
                    class_balance = {str(_bb_safe_val(u)): int(c) for u, c in zip(uniq, cnts)}
                return {
                    'ok': True,
                    'columns': cols,
                    'dtypes': dtypes,
                    'rows': rows,
                    'shape': shape,
                    'missingPct': missing_pct,
                    'classBalance': class_balance,
                    'note': note_msg or None,
                }
        except Exception:
            pass

    # List of dicts (e.g., RAG docs or JSON records)
    if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict):
        all_keys = []
        seen = set()
        for item in obj[:50]:
            for k in item.keys():
                ks = str(k)
                if ks not in seen:
                    seen.add(ks)
                    all_keys.append(ks)
        cols = all_keys
        shape = [len(obj), len(cols)]
        for c in cols:
            sample_val = next((it.get(c) for it in obj[:50] if it.get(c) is not None), None)
            dtypes[c] = type(sample_val).__name__ if sample_val is not None else 'unknown'
            miss = sum(1 for it in obj if it.get(c) is None or it.get(c) == '') / float(len(obj)) * 100.0
            missing_pct[c] = round(miss, 2)
        for item in obj[:15]:
            rows.append({c: _bb_safe_val(item.get(c)) for c in cols})
        return {
            'ok': True,
            'columns': cols,
            'dtypes': dtypes,
            'rows': rows,
            'shape': shape,
            'missingPct': missing_pct,
            'classBalance': None,
            'note': note_msg or None,
        }

    # 2D numpy array
    if hasattr(obj, 'shape') and hasattr(obj, 'dtype'):
        import numpy as np
        arr = np.asarray(obj)
        if arr.ndim == 2:
            n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
            cols = list(hint_cols[:n_cols]) if hint_cols and len(hint_cols) >= n_cols else [f'col_{i}' for i in range(n_cols)]
            shape = [n_rows, n_cols]
            for idx, c in enumerate(cols):
                dtypes[c] = str(arr.dtype)
                if np.issubdtype(arr.dtype, np.floating):
                    missing_pct[c] = round(float(np.isnan(arr[:, idx]).mean() * 100.0), 2)
                else:
                    missing_pct[c] = 0.0
            for r_i in range(min(15, n_rows)):
                rows.append({cols[c_i]: _bb_safe_val(arr[r_i, c_i]) for c_i in range(n_cols)})
            return {
                'ok': True,
                'columns': cols,
                'dtypes': dtypes,
                'rows': rows,
                'shape': shape,
                'missingPct': missing_pct,
                'classBalance': None,
                'note': note_msg or None,
            }

    return None

def _bb_run_preview(sample_code, seed, hint_cols):
    import csv, inspect
    # 1. Explicit sample_code from problem.yaml dataset_preview
    if sample_code and sample_code.strip():
        ns = {'__name__': '__preview__', 'SEED': int(seed)}
        exec(compile(sample_code, 'dataset_preview.py', 'exec'), ns)
        for fn_name in ('get_preview', 'preview', 'build_preview'):
            if fn_name in ns and callable(ns[fn_name]):
                out = ns[fn_name]()
                res = _bb_extract_preview_from_obj(out, hint_cols=hint_cols, note_msg='Generated from workspace preview')
                if res:
                    return res
        for var_name in ('preview', 'df', 'data', 'rows', 'dataset'):
            if var_name in ns:
                res = _bb_extract_preview_from_obj(ns[var_name], hint_cols=hint_cols, note_msg='Generated from workspace preview')
                if res:
                    return res

    # 2. CSV or JSON files in /workspace
    for root, _, filenames in os.walk('/workspace'):
        for fn in sorted(filenames):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, '/workspace')
            if fn.lower().endswith('.csv'):
                with open(full, 'r', encoding='utf-8') as fh:
                    reader = list(csv.DictReader(fh))
                if reader:
                    res = _bb_extract_preview_from_obj(reader, hint_cols=hint_cols, note_msg=f'Loaded from /workspace/{rel}')
                    if res:
                        return res
            elif fn.lower().endswith('.json'):
                with open(full, 'r', encoding='utf-8') as fh:
                    loaded = json.load(fh)
                res = _bb_extract_preview_from_obj(loaded, hint_cols=hint_cols, note_msg=f'Loaded from /workspace/{rel}')
                if res:
                    return res

    # 3. data_gen.py in /workspace
    if os.path.exists('/workspace/data_gen.py'):
        import data_gen
        for fn_name in (
            'build_dataset',
            'generate_dataset',
            'load_dataset',
            'make_dataset',
            'create_dataset',
            'build_corpus',
            'generate_data',
            'load_data',
        ):
            fn = getattr(data_gen, fn_name, None)
            if callable(fn):
                sig = inspect.signature(fn)
                if 'seed' in sig.parameters:
                    out = fn(seed=int(seed))
                else:
                    out = fn()
                res = _bb_extract_preview_from_obj(out, hint_cols=hint_cols, note_msg=f'Generated from /workspace/data_gen.py ({fn_name})')
                if res:
                    return res

    return {
        'ok': False,
        'columns': [],
        'dtypes': {},
        'rows': [],
        'shape': [0, 0],
        'missingPct': {},
        'error': 'No tabular dataset or generator found in /workspace.',
    }
`;

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    const py = await ensurePyodide(req.id, req.indexUrl, req.packages);

    if (req.type === 'warmup') {
      send({ id: req.id, kind: 'result', ok: true });
      return;
    }

    if (!locked) {
      lockDownScope(self);
      // Keep the engine's already-installed handler, but prevent submitted code from
      // replacing it and observing file contents from a later run.
      const messageHandler = self.onmessage;
      if (typeof messageHandler !== 'function') {
        throw new Error('Could not secure the Worker A message handler.');
      }
      for (
        let target: object | null = Object.getPrototypeOf(self);
        target && target !== Object.prototype;
        target = Object.getPrototypeOf(target)
      ) {
        if (Object.prototype.hasOwnProperty.call(target, 'onmessage')) {
          if (!Reflect.deleteProperty(target, 'onmessage')) {
            throw new Error('Could not secure the Worker A message handler prototype.');
          }
        }
      }
      Object.defineProperty(self, 'onmessage', {
        value: messageHandler,
        writable: false,
        configurable: false,
      });
      locked = true;
    }

    resetWorkspaceFiles(py, req.files);
    postStatus(
      req.id,
      'running',
      req.type === 'diagnosis'
        ? 'Running diagnosis suite...'
        : req.type === 'preview_data'
        ? 'Inspecting workspace dataset...'
        : 'Executing in Worker A sandbox...'
    );

    if (req.type === 'run') {
      py.globals.set('__bb_entry__', req.entryFile);
      const t0 = performance.now();
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
_out = _CappedWriter()
_err = _CappedWriter()
_ok = True
with contextlib.redirect_stdout(_out), contextlib.redirect_stderr(_err):
    try:
        with open(__bb_entry__, 'r', encoding='utf-8') as _fh:
            _src = _fh.read()
        exec(compile(_src, __bb_entry__, 'exec'), {'__name__': '__main__'})
    except Exception:
        _ok = False
        traceback.print_exc()
json.dumps({'ok': _ok, 'stdout': _out.getvalue_capped(), 'stderr': _err.getvalue_capped()})`
      )) as string;
      const elapsedMs = performance.now() - t0;
      const parsed = JSON.parse(raw) as { ok: boolean; stdout: string; stderr: string };
      send({ id: req.id, kind: 'result', ...parsed, elapsedMs, heapMb: getWasmHeapMb(py) });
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
_out = _CappedWriter()
_err = _CappedWriter()
_ok = True
_payload = None
with contextlib.redirect_stdout(_out), contextlib.redirect_stderr(_err):
    try:
        _ns = {'__name__': 'extract'}
        exec(compile(__bb_extract__, 'extract.py', 'exec'), _ns)
        _payload = _ns['run_extract'](seed=int(__bb_seed__))
    except Exception:
        _ok = False
        traceback.print_exc()
json.dumps({'ok': _ok, 'payload': _bb_sanitize_json(_payload), 'stdout': _out.getvalue_capped(), 'stderr': _err.getvalue_capped()}, allow_nan=False)`
      )) as string;
      const elapsedMs = performance.now() - t0;
      const parsed = JSON.parse(raw) as {
        ok: boolean;
        payload: unknown;
        stdout: string;
        stderr: string;
      };
      send({ id: req.id, kind: 'result', ...parsed, elapsedMs, heapMb: getWasmHeapMb(py) });
      return;
    }

    if (req.type === 'diagnosis') {
      py.globals.set('__bb_slug__', req.slug);
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
_ok = True
_error = ''
try:
    import test_diagnosis
    if hasattr(test_diagnosis, 'run_diagnosis'):
        test_diagnosis.run_diagnosis()
    elif __bb_slug__ == 'sim-target-leakage':
        import data_gen, features, splitter, pipeline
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
        test_diagnosis.check_rag(chunk_document, Retriever, QueryCache)
    else:
        raise ValueError(f'No diagnosis harness registered for {__bb_slug__}')
except Exception as _exc:
    _ok = False
    _error = str(_exc) or _exc.__class__.__name__
json.dumps({'ok': _ok, 'error': _error})`
      )) as string;
      const parsed = JSON.parse(raw) as { ok: boolean; error: string };
      send({ id: req.id, kind: 'result', ...parsed });
      return;
    }

    if (req.type === 'preview_data') {
      py.globals.set('__bb_sample_code__', req.sampleCode || '');
      py.globals.set('__bb_seed__', req.seed ?? 42);
      py.globals.set('__bb_hint_cols__', req.columns || []);
      const raw = (await py.runPythonAsync(
        `${RESET_SYS_SCRIPT}
${PREVIEW_DATA_SCRIPT}
try:
    _hint = list(__bb_hint_cols__) if __bb_hint_cols__ else None
    _preview = _bb_run_preview(__bb_sample_code__, __bb_seed__, _hint)
except Exception as _exc:
    _preview = {
        'ok': False,
        'columns': [],
        'dtypes': {},
        'rows': [],
        'shape': [0, 0],
        'missingPct': {},
        'error': str(_exc) or _exc.__class__.__name__,
    }
json.dumps(_preview, allow_nan=False)`
      )) as string;
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      send({ id: req.id, kind: 'result', preview: parsed });
    }
  } catch (err) {
    send({
      id: req.id,
      kind: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
