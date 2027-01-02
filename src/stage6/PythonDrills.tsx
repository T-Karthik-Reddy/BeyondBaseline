import React, { useState } from 'react';
import { CheckCircle2, Play, RotateCcw, XCircle } from 'lucide-react';
import { engine } from '../engine/engineClient';
import { DEFAULT_PYODIDE_CDN, recordDrillPass } from '../services/storage';

interface PythonDrill {
  id: string;
  title: string;
  difficulty: string;
  concept: string;
  prompt: string;
  starterCode: string;
  solutionCode: string;
  testCode: string;
  hint: string;
}

const STORAGE_KEY = 'bb-python-drills-v1';

const DRILLS: PythonDrill[] = [
  {
    id: 'streaming-batches',
    title: '1. Lazy Streaming Batch Generator',
    difficulty: 'Easy',
    concept: 'Generators / Memory',
    prompt: 'Implement stream_batches(rows, batch_size) as a true Python generator (using yield) so large datasets never materialize all batches in RAM at once. Return the last partial batch if len(rows) is not divisible by batch_size.',
    starterCode: `def stream_batches(rows, batch_size):
    # Bug: returns a list (materializes everything in memory)
    return [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
`,
    solutionCode: `def stream_batches(rows, batch_size):
    batch = []
    for item in rows:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
`,
    testCode: `
import types
gen = stream_batches(iter(range(7)), 3)
assert isinstance(gen, types.GeneratorType), "Must return a generator object (use yield)"
batches = list(gen)
assert batches == [[0, 1, 2], [3, 4, 5], [6]], f"Unexpected batches: {batches}"
assert list(stream_batches(iter([]), 4)) == [], "Empty iterator should yield no batches"
print("PASS: True lazy generator handles single-pass iterators and trailing partial batch.")
`,
    hint: 'Iterate `for item in rows:` (works on any iterator, not just lists!), accumulate into `batch`, and `yield batch` whenever full—plus `if batch: yield batch` at the end.',
  },
  {
    id: 'shallow-copy-aliasing',
    title: '2. Fix Shallow-Copy Config Aliasing Bug',
    difficulty: 'Easy',
    concept: 'Object Aliasing',
    prompt: 'clone_experiment(base_cfg, lr) should return a fresh experiment config with the updated learning rate without mutating base_cfg or sharing nested list/dict objects across experiments.',
    starterCode: `def clone_experiment(base_cfg, lr):
    # Bug: shallow .copy() shares nested dicts/lists like "augments" and "opt"!
    cfg = base_cfg.copy()
    cfg["opt"]["lr"] = lr
    return cfg
`,
    solutionCode: `import copy

def clone_experiment(base_cfg, lr):
    cfg = copy.deepcopy(base_cfg)
    cfg["opt"]["lr"] = lr
    return cfg
`,
    testCode: `
base = {"name": "resnet", "opt": {"lr": 1e-3, "wd": 1e-4}, "augments": ["flip"]}
c1 = clone_experiment(base, 5e-4)
c1["augments"].append("crop")
assert base["opt"]["lr"] == 1e-3, "Mutated base_cfg['opt']['lr']!"
assert base["augments"] == ["flip"], "Mutated shared base_cfg['augments'] list!"
assert c1["opt"]["lr"] == 5e-4
assert c1["augments"] == ["flip", "crop"]
print("PASS: Deep copy isolates nested optimizer dicts and augmentation lists.")
`,
    hint: 'Use `copy.deepcopy(base_cfg)` before modifying nested fields.',
  },
  {
    id: 'mutable-default-arg',
    title: '3. Mutable Default Argument Trap',
    difficulty: 'Easy',
    concept: 'Function Defaults',
    prompt: 'Fix log_metric(name, value, history=[]) so calling it for two separate training runs never leaks metrics from run 1 into run 2.',
    starterCode: `def log_metric(name, value, history=[]):
    # Bug: default list is created ONCE at function definition time!
    history.append((name, value))
    return history
`,
    solutionCode: `def log_metric(name, value, history=None):
    if history is None:
        history = []
    history.append((name, value))
    return history
`,
    testCode: `
r1 = log_metric("loss", 0.9)
r1 = log_metric("loss", 0.5, r1)
r2 = log_metric("loss", 1.2)
assert r1 == [("loss", 0.9), ("loss", 0.5)], f"r1 corrupted: {r1}"
assert r2 == [("loss", 1.2)], f"r2 leaked history from r1: {r2}"
print("PASS: Each independent run receives its own fresh history list.")
`,
    hint: 'Set the default to `history=None` and initialize `if history is None: history = []` inside the function body.',
  },
  {
    id: 'stable-feature-hash',
    title: '4. Order-Independent Feature Key Deduplication',
    difficulty: 'Medium',
    concept: 'Hashing / Dicts',
    prompt: 'dedup_records(records) receives feature dicts whose keys may appear in different insertion orders (e.g. {"a":1,"b":2} vs {"b":2,"a":1}). Keep the first occurrence of each unique logical record, preserving input order.',
    starterCode: `def dedup_records(records):
    seen = set()
    out = []
    for r in records:
        # Bug: tuple(r.items()) depends on dict insertion order!
        key = tuple(r.items())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out
`,
    solutionCode: `def dedup_records(records):
    seen = set()
    out = []
    for r in records:
        key = tuple(sorted(r.items()))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out
`,
    testCode: `
data = [
    {"user": "u1", "country": "IN"},
    {"country": "IN", "user": "u1"},
    {"user": "u2", "country": "US"},
    {"country": "US", "user": "u2"},
    {"user": "u1", "country": "US"},
]
res = dedup_records(data)
assert len(res) == 3, f"Expected 3 unique records, got {len(res)}: {res}"
assert res[0] == {"user": "u1", "country": "IN"}
assert res[1] == {"user": "u2", "country": "US"}
assert res[2] == {"user": "u1", "country": "US"}
print("PASS: Canonical sorted key deduplicates dicts regardless of key order.")
`,
    hint: 'Canonicalize each dict into `tuple(sorted(r.items()))` before checking `seen`.',
  },
  {
    id: 'sliding-window-leak',
    title: '5. Leak-Free Expanding Window Mean',
    difficulty: 'Medium',
    concept: 'Streaming / Leakage',
    prompt: 'Compute past_mean(xs): for each index i, return the mean of strictly earlier values xs[0:i] (or 0.0 for i == 0) in O(n) time without peeking at xs[i] or future values.',
    starterCode: `def past_mean(xs):
    # Bug 1: peeks at xs[i] (target leakage!)
    # Bug 2: O(n^2) slicing instead of running sum
    return [sum(xs[:i + 1]) / (i + 1) for i in range(len(xs))]
`,
    solutionCode: `def past_mean(xs):
    out = []
    running = 0.0
    for i, val in enumerate(xs):
        out.append(0.0 if i == 0 else running / i)
        running += val
    return out
`,
    testCode: `
vals = [10.0, 20.0, 30.0, 60.0]
got = past_mean(vals)
expected = [0.0, 10.0, 15.0, 20.0]
assert len(got) == len(expected)
assert all(abs(a - b) < 1e-9 for a, b in zip(got, expected)), f"Got {got}, expected {expected}"
assert past_mean([]) == []
# Verify O(n) performance on 20,000 items
big = past_mean([1.0] * 20000)
assert abs(big[-1] - 1.0) < 1e-9 and big[0] == 0.0
print("PASS: Strictly causal O(n) running mean with zero future leakage.")
`,
    hint: 'Maintain a `running` sum, append `running / i` (or `0.0` when `i == 0`) BEFORE adding `val` to `running`.',
  },
  {
    id: 'safe-json-nan',
    title: '6. Reject NaN / Inf in Telemetry JSON',
    difficulty: 'Medium',
    concept: 'Serialization Safety',
    prompt: 'Implement sanitize_metrics(d) replacing any non-finite float (NaN, +Inf, -Inf) with None so RFC 8259 JSON serialization stays valid across workers.',
    starterCode: `def sanitize_metrics(d):
    # Bug: leaves NaN / inf untouched, breaking strict JSON parsers
    return dict(d)
`,
    solutionCode: `import math

def sanitize_metrics(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = None
        else:
            out[k] = v
    return out
`,
    testCode: `
import json
raw = {"loss": float("nan"), "lr": 0.001, "grad": float("inf"), "neg": float("-inf"), "step": 10}
clean = sanitize_metrics(raw)
assert clean == {"loss": None, "lr": 0.001, "grad": None, "neg": None, "step": 10}, f"Got {clean}"
dumped = json.dumps(clean, allow_nan=False)
assert "null" in dumped
print("PASS: Non-finite floats sanitized for strict RFC 8259 JSON.")
`,
    hint: 'Use `math.isfinite(v)` when `isinstance(v, float)`.',
  },
  {
    id: 'lru-memo-cache',
    title: '7. Bounded LRU Cache for Feature Lookups',
    difficulty: 'Medium',
    concept: 'Memory Bounds',
    prompt: 'Implement a bounded cache class BoundedCache(max_size) with get(key) and set(key, val) that evicts the least-recently-used key when full (prevents unbounded RAM leaks in inference servers).',
    starterCode: `class BoundedCache:
    def __init__(self, max_size):
        self.max_size = max_size
        self.store = {}  # Bug: never evicts!

    def get(self, key):
        return self.store.get(key)

    def set(self, key, val):
        self.store[key] = val
`,
    solutionCode: `from collections import OrderedDict

class BoundedCache:
    def __init__(self, max_size):
        self.max_size = max_size
        self.store = OrderedDict()

    def get(self, key):
        if key not in self.store:
            return None
        self.store.move_to_end(key)
        return self.store[key]

    def set(self, key, val):
        if key in self.store:
            self.store.move_to_end(key)
        self.store[key] = val
        while len(self.store) > self.max_size:
            self.store.popitem(last=False)
`,
    testCode: `
c = BoundedCache(2)
c.set("a", 1)
c.set("b", 2)
assert c.get("a") == 1  # refreshes "a"
c.set("c", 3)           # must evict "b", NOT "a"
assert c.get("b") is None, "LRU item 'b' should have been evicted"
assert c.get("a") == 1 and c.get("c") == 3
print("PASS: OrderedDict LRU cache enforces strict max_size and eviction order.")
`,
    hint: 'Use `collections.OrderedDict` with `move_to_end(key)` on access/update and `popitem(last=False)` to evict the oldest entry.',
  },
  {
    id: 'deterministic-seed-split',
    title: '8. Deterministic Hash-Based Train/Test Split',
    difficulty: 'Easy',
    concept: 'Reproducibility',
    prompt: 'Implement assign_split(entity_id, test_frac=0.2) returning "test" or "train" deterministically across Python runs (do NOT use built-in hash(), which is randomized by PYTHONHASHSEED).',
    starterCode: `def assign_split(entity_id, test_frac=0.2):
    # Bug: Python built-in hash() changes across processes!
    return "test" if (hash(entity_id) % 100) < int(test_frac * 100) else "train"
`,
    solutionCode: `import hashlib

def assign_split(entity_id, test_frac=0.2):
    digest = hashlib.sha256(str(entity_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2 ** 32)
    return "test" if bucket < test_frac else "train"
`,
    testCode: `
expected_map = {
    "user_0": "train", "user_1": "train", "user_2": "train", "user_3": "train",
    "user_4": "test", "user_7": "train", "user_10": "train",
    "user_13": "test", "user_19": "test", "user_42": "train",
}
for eid, exp in expected_map.items():
    got = assign_split(eid, 0.2)
    assert got == exp, f"assign_split({eid!r}, 0.2) returned {got!r}, expected {exp!r} (use SHA-256 first 4 bytes / 2**32, not built-in hash()!)"
test_cnt = sum(1 for i in range(500) if assign_split(f"u_{i}", 0.2) == "test")
assert 70 <= test_cnt <= 130, f"Expected ~100 test users out of 500, got {test_cnt}"
print(f"PASS: Stable SHA-256 split matches fixed expected mapping ({test_cnt}/500 = {test_cnt/5:.1f}% test).")
`,
    hint: 'Hash UTF-8 bytes with `hashlib.sha256(...)`, read the first 4 bytes as an integer, and divide by `2**32`.',
  },
];

function loadSolved(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}

export const PythonDrills: React.FC<{ pyodideIndexUrl?: string }> = ({
  pyodideIndexUrl = DEFAULT_PYODIDE_CDN,
}) => {
  const [idx, setIdx] = useState(0);
  const [codes, setCodes] = useState<Record<string, string>>(() =>
    Object.fromEntries(DRILLS.map((d) => [d.id, d.starterCode]))
  );
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Runs in sandboxed Pyodide Worker A (pure Python stdlib)');
  const [output, setOutput] = useState<{ ok: boolean; stdout: string; stderr: string } | null>(null);
  const [showHint, setShowHint] = useState(false);
  const [solved, setSolved] = useState<Record<string, boolean>>(loadSolved);

  const drill = DRILLS[idx];
  const currentCode = codes[drill.id] ?? drill.starterCode;
  const solvedCount = DRILLS.filter((d) => solved[d.id]).length;

  const runCheck = async () => {
    setBusy(true);
    setOutput(null);
    const script = `${currentCode}\n\n# --- Grading Harness ---\n${drill.testCode}\n`;
    const res = await engine.runSnippet(
      { 'drill.py': script },
      'drill.py',
      [],
      pyodideIndexUrl,
      10000,
      (_p, d) => setStatus(d)
    );
    setBusy(false);
    setOutput({ ok: res.ok, stdout: res.stdout, stderr: res.stderr });
    if (res.ok) {
      setStatus('All assertions passed!');
      const next = { ...loadSolved(), ...solved, [drill.id]: true };
      setSolved(next);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      recordDrillPass(drill.id, 'python');
    } else {
      setStatus('Assertion or runtime failure');
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-2">
          {DRILLS.map((d, i) => (
            <button
              key={d.id}
              type="button"
              onClick={() => {
                setIdx(i);
                setOutput(null);
                setShowHint(false);
              }}
              className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{
                background: i === idx ? 'var(--accent-soft)' : 'var(--surface)',
                borderColor: i === idx ? 'var(--accent)' : 'var(--border)',
                color: i === idx ? 'var(--accent)' : 'var(--text)',
              }}
            >
              {solved[d.id] && <CheckCircle2 size={12} style={{ color: 'var(--ok)' }} />}
              {d.title.split('.')[0]}. {d.concept}
            </button>
          ))}
        </div>
        <span className="text-xs font-mono" style={{ color: 'var(--muted)' }}>
          Mastered: {solvedCount}/{DRILLS.length}
        </span>
      </div>

      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold">{drill.title}</h2>
            <p className="text-xs mt-0.5 leading-relaxed" style={{ color: 'var(--muted)' }}>{drill.prompt}</p>
          </div>
          <span className="text-[11px] font-semibold px-2 py-0.5 rounded shrink-0" style={{ background: 'var(--surface-2)' }}>
            {drill.difficulty} · {drill.concept}
          </span>
        </div>

        <label className="block">
          <span className="sr-only">Python code editor</span>
          <textarea
            id={`py-drill-${drill.id}`}
            name={`py-drill-${drill.id}`}
            rows={8}
            spellCheck={false}
            value={currentCode}
            onChange={(e) => setCodes((prev) => ({ ...prev, [drill.id]: e.target.value }))}
            className="w-full p-3 rounded-lg border text-xs font-mono leading-relaxed"
            style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
          />
        </label>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={runCheck}
            className="text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={13} /> {busy ? 'Running...' : 'Run & Grade Python'}
          </button>
          <button
            type="button"
            onClick={() => setShowHint((h) => !h)}
            className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            {showHint ? 'Hide Hint' : 'Show Hint'}
          </button>
          <button
            type="button"
            onClick={() => setCodes((prev) => ({ ...prev, [drill.id]: drill.solutionCode }))}
            className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            Load Solution
          </button>
          <button
            type="button"
            onClick={() => {
              setCodes((prev) => ({ ...prev, [drill.id]: drill.starterCode }));
              setOutput(null);
            }}
            className="text-xs px-2.5 py-2 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            aria-label="Reset Python drill"
          >
            <RotateCcw size={12} />
          </button>
          <span className="text-[11px] font-mono ml-auto" style={{ color: 'var(--muted)' }}>
            {status}
          </span>
        </div>

        {showHint && (
          <div className="text-xs px-3 py-2 rounded-lg border" style={{ background: 'var(--accent-soft)', borderColor: 'var(--accent)' }}>
            Hint: {drill.hint}
          </div>
        )}

        {output && (
          <div
            className="text-xs font-mono px-3 py-2.5 rounded-lg border space-y-1 whitespace-pre-wrap"
            style={{
              background: output.ok ? 'var(--ok-bg)' : 'var(--danger-bg)',
              borderColor: output.ok ? 'var(--ok)' : 'var(--danger)',
              color: output.ok ? 'var(--ok)' : 'var(--danger)',
            }}
          >
            <div className="font-bold flex items-center gap-1.5 font-sans">
              {output.ok ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
              {output.ok ? 'Passed!' : 'Failed'}
            </div>
            {output.stdout && <div style={{ color: 'var(--text)' }}>{output.stdout}</div>}
            {output.stderr && <div>{output.stderr}</div>}
          </div>
        )}
      </div>
    </div>
  );
};
