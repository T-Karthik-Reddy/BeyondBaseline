import React, { useEffect, useMemo, useState } from 'react';
import { Database, Download, Eye, RefreshCw } from 'lucide-react';

interface BundledDataset {
  id: string;
  file: string;
  filename: string;
  title: string;
  task: string;
  useCase: string;
  rows: number;
  cols: number;
  columns: string[];
  sizeBytes: number;
  license: string;
}

type DatasetMode = 'classification' | 'regression' | 'drift-timeseries';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u = Math.max(1e-7, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const DatasetGenerator: React.FC = () => {
  const [mode, setMode] = useState<DatasetMode>('classification');
  const [rows, setRows] = useState(200);
  const [seed, setSeed] = useState(42);
  const [noise, setNoise] = useState(0.35);
  const [missingPct, setMissingPct] = useState(8);
  const [posRate, setPosRate] = useState(0.25);
  const [driftShift, setDriftShift] = useState(1.2);
  const [library, setLibrary] = useState<BundledDataset[]>([]);
  const [previewed, setPreviewed] = useState<{ title: string; cols: string[]; rows: string[][] } | null>(null);

  useEffect(() => {
    fetch('./datasets/manifest.json')
      .then((r) => (r.ok ? r.json() : []))
      .then((data) => {
        if (Array.isArray(data)) setLibrary(data as BundledDataset[]);
      })
      .catch(() => {
        // offline or missing manifest
      });
  }, []);

  const previewDataset = async (ds: BundledDataset) => {
    try {
      const text = await fetch(ds.file).then((r) => r.text());
      const lines = text.trim().split('\n').slice(0, 9);
      const cols = (lines[0] || '').split(',');
      const rows = lines.slice(1).map((ln) => ln.split(','));
      setPreviewed({ title: ds.title, cols, rows });
    } catch {
      setPreviewed(null);
    }
  };

  const generated = useMemo(() => {
    const rng = mulberry32(seed);
    const cols =
      mode === 'classification'
        ? ['x1', 'x2', 'x3_collinear', 'label']
        : mode === 'regression'
        ? ['x1', 'x2', 'x3_collinear', 'target']
        : ['t', 'split', 'x1', 'x2', 'label'];

    const data: (string | number)[][] = [];
    let positives = 0;

    for (let i = 0; i < rows; i++) {
      const x1Base = randNormal(rng);
      const x2Base = randNormal(rng);
      const isOod = mode === 'drift-timeseries' && i >= Math.floor(rows * 0.7);
      const x1 = Number((x1Base + (isOod ? driftShift : 0)).toFixed(3));
      const x2 = Number((x2Base - (isOod ? driftShift * 0.5 : 0)).toFixed(3));
      const x3 = Number((0.92 * x1 + 0.18 * randNormal(rng)).toFixed(3));

      const missing = (v: number) => (rng() * 100 < missingPct ? '' : v);

      if (mode === 'classification') {
        const logit = 1.1 * x1Base - 0.8 * x2Base + randNormal(rng) * noise;
        const p = 1 / (1 + Math.exp(-logit));
        const label = p > 1 - posRate ? 1 : 0;
        positives += label;
        data.push([missing(x1), missing(x2), missing(x3), label]);
      } else if (mode === 'regression') {
        const y = Number((2.4 * x1Base - 1.5 * x2Base + 0.5 * x1Base * x2Base + randNormal(rng) * noise).toFixed(3));
        data.push([missing(x1), missing(x2), missing(x3), y]);
      } else {
        const y = x1Base - 0.7 * x2Base + randNormal(rng) * noise > 0 ? 1 : 0;
        positives += y;
        data.push([i, isOod ? 'ood_test' : 'train', missing(x1), missing(x2), y]);
      }
    }

    const csv = [cols.join(','), ...data.map((r) => r.join(','))].join('\n');
    return { cols, data, csv, posRatio: rows ? positives / rows : 0 };
  }, [mode, rows, seed, noise, missingPct, posRate, driftShift]);

  const downloadCsv = () => {
    const blob = new Blob([generated.csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `beyondbaseline-${mode}-seed${seed}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border p-4 space-y-4" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold">Configurable Synthetic Dataset Generator</h2>
            <p className="text-xs" style={{ color: 'var(--muted)' }}>
              Generate reproducible tabular or drifted datasets locally in the browser—preview and download as CSV for Colab, Kaggle, or local notebooks.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSeed((s) => s + 1)}
              className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <RefreshCw size={12} /> New Seed ({seed})
            </button>
            <button
              type="button"
              onClick={downloadCsv}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
            >
              <Download size={12} /> Export CSV
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium">Dataset Type</span>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as DatasetMode)}
              className="w-full px-2.5 py-1.5 rounded-lg border"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <option value="classification">Binary Classification (Imbalanced + Collinear)</option>
              <option value="regression">Nonlinear Regression (Interaction Term)</option>
              <option value="drift-timeseries">Time-Series with Covariate Drift</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-medium">Rows: <span className="font-mono">{rows}</span></span>
            <input type="range" min={50} max={2000} step={50} value={rows} onChange={(e) => setRows(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="font-medium">Noise σ: <span className="font-mono">{noise.toFixed(2)}</span></span>
            <input type="range" min={0} max={2} step={0.05} value={noise} onChange={(e) => setNoise(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <span className="font-medium">Missingness %: <span className="font-mono">{missingPct}%</span></span>
            <input type="range" min={0} max={40} step={2} value={missingPct} onChange={(e) => setMissingPct(Number(e.target.value))} className="w-full" />
          </label>
          {mode === 'classification' && (
            <label className="space-y-1">
              <span className="font-medium">Target Rate: <span className="font-mono">{(posRate * 100).toFixed(0)}%</span></span>
              <input type="range" min={0.05} max={0.5} step={0.05} value={posRate} onChange={(e) => setPosRate(Number(e.target.value))} className="w-full" />
            </label>
          )}
          {mode === 'drift-timeseries' && (
            <label className="space-y-1">
              <span className="font-medium">OOD Drift Shift: <span className="font-mono">{driftShift.toFixed(1)}σ</span></span>
              <input type="range" min={0} max={3} step={0.2} value={driftShift} onChange={(e) => setDriftShift(Number(e.target.value))} className="w-full" />
            </label>
          )}
        </div>

        <div className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
          Generated {generated.data.length} rows × {generated.cols.length} cols
          {mode !== 'regression' ? ` · Positive rate: ${(generated.posRatio * 100).toFixed(1)}%` : ''}
          {' · Showing first 12 rows'}
        </div>

        <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
          <table className="bb-table text-[11px] font-mono">
            <thead>
              <tr>
                {generated.cols.map((c) => (
                  <th key={c} className="px-3 py-2 text-left font-semibold">{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {generated.data.slice(0, 12).map((row, ri) => (
                <tr key={ri} className="border-t" style={{ borderColor: 'var(--border)' }}>
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-3 py-1.5">{cell === '' ? 'NULL' : String(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Bundled 15-Dataset Offline Library */}
      {library.length > 0 && (
        <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold flex items-center gap-1.5">
                <Database size={15} style={{ color: 'var(--accent)' }} /> Bundled Offline Dataset Library ({library.length} CSVs)
              </h2>
              <p className="text-xs" style={{ color: 'var(--muted)' }}>
                Compact CC0 / synthetic benchmark datasets served locally with zero external dependencies ({(library.reduce((a, b) => a + b.sizeBytes, 0) / 1024).toFixed(1)} KB total).
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {library.map((ds) => (
              <div key={ds.id} className="p-3 rounded-lg border flex flex-col justify-between gap-2 text-xs" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                <div className="space-y-1">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-semibold">{ds.title}</span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border shrink-0" style={{ borderColor: 'var(--border)', color: 'var(--muted)' }}>
                      {ds.rows}×{ds.cols}
                    </span>
                  </div>
                  <div className="text-[11px]" style={{ color: 'var(--muted)' }}>{ds.task} · {ds.useCase}</div>
                </div>
                <div className="flex items-center justify-between gap-2 pt-1">
                  <span className="text-[10px] font-mono" style={{ color: 'var(--muted)' }}>{(ds.sizeBytes / 1024).toFixed(1)} KB</span>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => void previewDataset(ds)}
                      className="text-[11px] font-medium px-2 py-1 rounded border flex items-center gap-1 cursor-pointer"
                      style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                    >
                      <Eye size={11} /> Preview
                    </button>
                    <a
                      href={ds.file}
                      download={ds.filename}
                      className="text-[11px] font-semibold px-2 py-1 rounded flex items-center gap-1"
                      style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
                    >
                      <Download size={11} /> CSV
                    </a>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {previewed && (
            <div className="space-y-1.5 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold">Preview: {previewed.title} (first {previewed.rows.length} rows)</span>
                <button type="button" onClick={() => setPreviewed(null)} className="text-[11px] underline cursor-pointer" style={{ color: 'var(--muted)' }}>
                  Close preview
                </button>
              </div>
              <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
                <table className="bb-table text-[11px] font-mono">
                  <thead>
                    <tr>{previewed.cols.map((c) => <th key={c} className="px-2.5 py-1.5 text-left font-semibold">{c}</th>)}</tr>
                  </thead>
                  <tbody>
                    {previewed.rows.map((r, ri) => (
                      <tr key={ri} className="border-t" style={{ borderColor: 'var(--border)' }}>
                        {r.map((cell, ci) => <td key={ci} className="px-2.5 py-1">{cell || 'NULL'}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
