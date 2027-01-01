import React, { useState } from 'react';
import { FolderPlus, Play, Trash2 } from 'lucide-react';
import { engine } from '../engine/engineClient';
import { DEFAULT_PYODIDE_CDN } from '../services/storage';

interface ScratchProject {
  id: string;
  title: string;
  code: string;
  packages: string[];
  updatedAt: string;
  lastRun?: { ok: boolean; stdout: string; stderr: string; elapsedMs: number; hash: string };
}

const STORAGE_KEY = 'bb-scratchpad-v1';

const DEFAULT_PROJECTS: ScratchProject[] = [
  {
    id: 'starter-exp',
    title: 'Bootstrap F1 Experiment',
    packages: ['numpy'],
    updatedAt: new Date().toISOString(),
    code: `import numpy as np

rng = np.random.default_rng(42)
scores = np.clip(rng.normal(0.84, 0.04, size=200), 0.0, 1.0)
boots = [rng.choice(scores, size=len(scores), replace=True).mean() for _ in range(500)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"Mean={scores.mean():.4f} | 95% Bootstrap CI=[{lo:.4f}, {hi:.4f}]")
`,
  },
];

function quickHash(text: string): string {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function loadProjects(): ScratchProject[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw || raw.length > 500_000) return DEFAULT_PROJECTS;
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return DEFAULT_PROJECTS;
    const clean = parsed
      .filter((p): p is ScratchProject =>
        Boolean(
          p &&
            typeof p === 'object' &&
            typeof (p as ScratchProject).id === 'string' &&
            typeof (p as ScratchProject).title === 'string' &&
            typeof (p as ScratchProject).code === 'string' &&
            Array.isArray((p as ScratchProject).packages)
        )
      )
      .slice(0, 30)
      .map((p) => ({
        ...p,
        title: p.title.slice(0, 80),
        code: p.code.slice(0, 100_000),
        packages: p.packages.filter((x) => x === 'numpy' || x === 'pandas' || x === 'scikit-learn' || x === 'scipy'),
      }));
    return clean.length > 0 ? clean : DEFAULT_PROJECTS;
  } catch {
    return DEFAULT_PROJECTS;
  }
}

export const ProjectsScratchpad: React.FC<{ pyodideIndexUrl?: string }> = ({
  pyodideIndexUrl = DEFAULT_PYODIDE_CDN,
}) => {
  const [projects, setProjects] = useState<ScratchProject[]>(loadProjects);
  const [activeId, setActiveId] = useState<string>(() => loadProjects()[0]?.id || DEFAULT_PROJECTS[0].id);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Local-only workspace saved in browser storage');

  const active = projects.find((p) => p.id === activeId) || projects[0];

  const persist = (next: ScratchProject[]) => {
    setProjects(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore quota
    }
  };

  const addProject = () => {
    const p: ScratchProject = {
      id: `proj-${Date.now()}`,
      title: `Scratchpad ${projects.length + 1}`,
      packages: ['numpy'],
      updatedAt: new Date().toISOString(),
      code: `import numpy as np\n\nprint("Hello from BeyondBaseline local scratchpad!", np.arange(5))\n`,
    };
    persist([p, ...projects]);
    setActiveId(p.id);
  };

  const deleteProject = (id: string) => {
    if (projects.length <= 1) return;
    const next = projects.filter((p) => p.id !== id);
    persist(next);
    if (activeId === id) setActiveId(next[0].id);
  };

  const updateActive = (patch: Partial<ScratchProject>) => {
    const next = projects.map((p) =>
      p.id === active.id ? { ...p, ...patch, updatedAt: new Date().toISOString() } : p
    );
    persist(next);
  };

  const runActive = async () => {
    setBusy(true);
    const res = await engine.runSnippet(
      { 'main.py': active.code },
      'main.py',
      active.packages,
      pyodideIndexUrl,
      15000,
      (_p, d) => setStatus(d)
    );
    setBusy(false);
    const hash = quickHash(active.code);
    updateActive({
      lastRun: { ok: res.ok, stdout: res.stdout, stderr: res.stderr, elapsedMs: res.elapsedMs, hash },
    });
    setStatus(res.ok ? `Completed in ${res.elapsedMs.toFixed(0)} ms · hash ${hash}` : 'Execution error');
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-3 space-y-2">
        <button
          type="button"
          onClick={addProject}
          className="w-full text-xs font-semibold px-3 py-2 rounded-lg border flex items-center justify-center gap-1.5 cursor-pointer"
          style={{ background: 'var(--accent)', color: 'var(--accent-text)', borderColor: 'var(--accent)' }}
        >
          <FolderPlus size={13} /> New Script
        </button>
        <div className="space-y-1.5">
          {projects.map((p) => (
            <div
              key={p.id}
              className="flex items-center justify-between gap-1 px-3 py-2 rounded-lg border text-xs cursor-pointer"
              style={{
                background: p.id === active.id ? 'var(--accent-soft)' : 'var(--surface)',
                borderColor: p.id === active.id ? 'var(--accent)' : 'var(--border)',
              }}
              onClick={() => setActiveId(p.id)}
            >
              <span className="truncate font-medium">{p.title}</span>
              {projects.length > 1 && (
                <button
                  type="button"
                  aria-label={`Delete ${p.title}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    deleteProject(p.id);
                  }}
                  className="p-0.5 opacity-60 hover:opacity-100 cursor-pointer"
                >
                  <Trash2 size={12} />
                </button>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="lg:col-span-9 rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            aria-label="Project title"
            value={active.title}
            onChange={(e) => updateActive({ title: e.target.value })}
            className="text-sm font-bold px-2.5 py-1 rounded border flex-1 min-w-[180px]"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          />
          <button
            type="button"
            disabled={busy}
            onClick={runActive}
            className="text-xs font-semibold px-4 py-1.5 rounded-lg flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={13} /> {busy ? 'Running...' : 'Run Script'}
          </button>
        </div>

        <label className="block">
          <span className="sr-only">Scratchpad Python code</span>
          <textarea
            id="scratchpad-editor"
            rows={11}
            spellCheck={false}
            value={active.code}
            onChange={(e) => updateActive({ code: e.target.value })}
            className="w-full p-3 rounded-lg border text-xs font-mono leading-relaxed"
            style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
          />
        </label>

        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
          <span>Packages: {active.packages.join(', ') || 'stdlib'}</span>
          <span>{status}</span>
        </div>

        {active.lastRun && (
          <div
            className="p-3 rounded-lg border text-xs font-mono whitespace-pre-wrap space-y-1"
            style={{
              background: active.lastRun.ok ? 'var(--surface-2)' : 'var(--danger-bg)',
              borderColor: active.lastRun.ok ? 'var(--border)' : 'var(--danger)',
            }}
          >
            <div className="text-[10.5px]" style={{ color: 'var(--muted)' }}>
              Exit {active.lastRun.ok ? 'OK' : 'ERR'} · {active.lastRun.elapsedMs.toFixed(0)} ms · Code hash: {active.lastRun.hash}
            </div>
            {active.lastRun.stdout && <div>{active.lastRun.stdout}</div>}
            {active.lastRun.stderr && <div style={{ color: 'var(--danger)' }}>{active.lastRun.stderr}</div>}
          </div>
        )}
      </div>
    </div>
  );
};
