import React, { useMemo, useState } from 'react';
import { RefreshCw, ShieldCheck } from 'lucide-react';

interface Row {
  id: number;
  slice: 'EU' | 'US' | 'APAC';
  tenure: 'new' | 'established';
  amount: number;
  velocity: number;
  deviceAge: number;
  yTrue: 0 | 1;
  prob: number;
}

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

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function scoreRow(amount: number, velocity: number, deviceAge: number): number {
  return sigmoid(1.35 * velocity + 0.9 * amount - 0.55 * deviceAge - 0.25);
}

export const RobustnessLab: React.FC = () => {
  const [seed, setSeed] = useState(42);
  const [threshold, setThreshold] = useState(0.5);
  const [sliceFilter, setSliceFilter] = useState<'ALL' | 'EU' | 'US' | 'APAC' | 'new' | 'established'>('ALL');
  const [noiseEps, setNoiseEps] = useState(0.25);

  const dataset = useMemo<Row[]>(() => {
    const rng = mulberry32(seed);
    const slices: Row['slice'][] = ['EU', 'US', 'APAC'];
    const rows: Row[] = [];
    for (let i = 0; i < 360; i++) {
      const slice = slices[i % 3];
      const tenure: Row['tenure'] = rng() < 0.35 ? 'new' : 'established';
      const amount = (rng() - 0.5) * 3.0;
      const velocity = (rng() - 0.5) * 3.0 + (slice === 'APAC' ? 0.45 : 0);
      const deviceAge = (rng() - 0.5) * 3.0 + (tenure === 'new' ? -0.6 : 0.4);
      const trueLogit = 1.4 * velocity + 0.95 * amount - 0.5 * deviceAge - 0.2 + (tenure === 'new' ? 0.55 : 0);
      const yTrue: 0 | 1 = rng() < sigmoid(trueLogit) ? 1 : 0;
      const prob = scoreRow(amount, velocity, deviceAge);
      rows.push({ id: i + 1, slice, tenure, amount, velocity, deviceAge, yTrue, prob });
    }
    return rows;
  }, [seed]);

  const computeStats = (rows: Row[], th: number) => {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    for (const r of rows) {
      const pred = r.prob >= th ? 1 : 0;
      if (pred === 1 && r.yTrue === 1) tp++;
      else if (pred === 1 && r.yTrue === 0) fp++;
      else if (pred === 0 && r.yTrue === 1) fn++;
      else tn++;
    }
    const n = Math.max(1, rows.length);
    const acc = (tp + tn) / n;
    const fpr = fp + tn === 0 ? 0 : fp / (fp + tn);
    const tpr = tp + fn === 0 ? 0 : tp / (tp + fn);
    const selRate = (tp + fp) / n;
    const prec = tp + fp === 0 ? 0 : tp / (tp + fp);
    const f1 = prec + tpr === 0 ? 0 : (2 * prec * tpr) / (prec + tpr);
    return { tp, fp, fn, tn, acc, prec, tpr, fpr, selRate, f1, count: rows.length };
  };

  const filtered = useMemo(() => {
    if (sliceFilter === 'ALL') return dataset;
    if (sliceFilter === 'new' || sliceFilter === 'established') {
      return dataset.filter((r) => r.tenure === sliceFilter);
    }
    return dataset.filter((r) => r.slice === sliceFilter);
  }, [dataset, sliceFilter]);

  const cm = useMemo(() => computeStats(filtered, threshold), [filtered, threshold]);

  const errorExamples = useMemo(() => {
    return filtered
      .filter((r) => (r.prob >= threshold ? 1 : 0) !== r.yTrue)
      .sort((a, b) => Math.abs(b.prob - threshold) - Math.abs(a.prob - threshold))
      .slice(0, 6);
  }, [filtered, threshold]);

  const sliceAudit = useMemo(() => {
    const groups: { name: string; rows: Row[] }[] = [
      { name: 'Region: EU', rows: dataset.filter((r) => r.slice === 'EU') },
      { name: 'Region: US', rows: dataset.filter((r) => r.slice === 'US') },
      { name: 'Region: APAC', rows: dataset.filter((r) => r.slice === 'APAC') },
      { name: 'Tenure: new', rows: dataset.filter((r) => r.tenure === 'new') },
      { name: 'Tenure: established', rows: dataset.filter((r) => r.tenure === 'established') },
    ];
    const items = groups.map((g) => ({ name: g.name, ...computeStats(g.rows, threshold) }));
    const regionItems = items.slice(0, 3);
    const dpGap = Math.max(...regionItems.map((i) => i.selRate)) - Math.min(...regionItems.map((i) => i.selRate));
    const eoGap = Math.max(...regionItems.map((i) => i.tpr)) - Math.min(...regionItems.map((i) => i.tpr));
    return { items, dpGap, eoGap };
  }, [dataset, threshold]);

  // Permutation Feature Importance (measures accuracy drop when shuffling each feature column)
  const importance = useMemo(() => {
    const baseAcc = computeStats(dataset, threshold).acc;
    const rng = mulberry32(seed + 99);
    const features: { key: 'velocity' | 'amount' | 'deviceAge'; label: string }[] = [
      { key: 'velocity', label: 'Transaction Velocity' },
      { key: 'amount', label: 'Amount (z-score)' },
      { key: 'deviceAge', label: 'Device Age' },
    ];
    return features
      .map((f) => {
        const vals = dataset.map((r) => r[f.key]);
        for (let i = vals.length - 1; i > 0; i--) {
          const j = Math.floor(rng() * (i + 1));
          [vals[i], vals[j]] = [vals[j], vals[i]];
        }
        let correct = 0;
        for (let i = 0; i < dataset.length; i++) {
          const r = dataset[i];
          const p = scoreRow(
            f.key === 'amount' ? vals[i] : r.amount,
            f.key === 'velocity' ? vals[i] : r.velocity,
            f.key === 'deviceAge' ? vals[i] : r.deviceAge
          );
          if ((p >= threshold ? 1 : 0) === r.yTrue) correct++;
        }
        return { label: f.label, drop: Math.max(0, baseAcc - correct / dataset.length) };
      })
      .sort((a, b) => b.drop - a.drop);
  }, [dataset, threshold, seed]);

  // Adversarial perturbation flip rate
  const advFlipRate = useMemo(() => {
    let flips = 0;
    const rng = mulberry32(seed + 777);
    for (const r of dataset) {
      const orig = r.prob >= threshold ? 1 : 0;
      const pPert = scoreRow(
        r.amount + (rng() < 0.5 ? -noiseEps : noiseEps),
        r.velocity + (rng() < 0.5 ? -noiseEps : noiseEps),
        r.deviceAge + (rng() < 0.5 ? -noiseEps : noiseEps)
      );
      if ((pPert >= threshold ? 1 : 0) !== orig) flips++;
    }
    return (flips / dataset.length) * 100;
  }, [dataset, threshold, noiseEps, seed]);

  const maxDrop = Math.max(0.05, ...importance.map((x) => x.drop));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border p-3 text-xs" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 font-medium">
            Slice Filter:
            <select
              value={sliceFilter}
              onChange={(e) => setSliceFilter(e.target.value as typeof sliceFilter)}
              className="px-2 py-1 rounded border"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <option value="ALL">All Slices (360)</option>
              <option value="EU">Region: EU</option>
              <option value="US">Region: US</option>
              <option value="APAC">Region: APAC</option>
              <option value="new">Tenure: new</option>
              <option value="established">Tenure: established</option>
            </select>
          </label>
          <label className="flex items-center gap-2 font-medium">
            Threshold: <span className="font-mono">{threshold.toFixed(2)}</span>
            <input type="range" min={0.15} max={0.85} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
          </label>
        </div>
        <button
          type="button"
          onClick={() => setSeed((s) => s + 1)}
          className="px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
          style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
        >
          <RefreshCw size={12} /> Reseed ({seed})
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Confusion Matrix & Error Analysis Slicer */}
        <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h2 className="text-sm font-bold">1. Error Analysis Slicer (Confusion Matrix)</h2>
          <div className="grid grid-cols-2 gap-2 text-center text-xs">
            <div className="p-3 rounded-lg border" style={{ background: 'var(--ok-bg)', borderColor: 'var(--ok)' }}>
              <div className="text-[10px]" style={{ color: 'var(--muted)' }}>True Positive (TP)</div>
              <div className="font-mono font-bold text-lg">{cm.tp}</div>
            </div>
            <div className="p-3 rounded-lg border" style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)' }}>
              <div className="text-[10px]" style={{ color: 'var(--muted)' }}>False Positive (FP)</div>
              <div className="font-mono font-bold text-lg">{cm.fp}</div>
            </div>
            <div className="p-3 rounded-lg border" style={{ background: 'var(--danger-bg)', borderColor: 'var(--danger)' }}>
              <div className="text-[10px]" style={{ color: 'var(--muted)' }}>False Negative (FN)</div>
              <div className="font-mono font-bold text-lg">{cm.fn}</div>
            </div>
            <div className="p-3 rounded-lg border" style={{ background: 'var(--ok-bg)', borderColor: 'var(--ok)' }}>
              <div className="text-[10px]" style={{ color: 'var(--muted)' }}>True Negative (TN)</div>
              <div className="font-mono font-bold text-lg">{cm.tn}</div>
            </div>
          </div>
          <div className="flex justify-between text-[11px] font-mono px-2 py-1.5 rounded" style={{ background: 'var(--surface-2)' }}>
            <span>Acc: {(cm.acc * 100).toFixed(1)}%</span>
            <span>F1: {cm.f1.toFixed(3)}</span>
            <span>TPR: {(cm.tpr * 100).toFixed(1)}%</span>
            <span>FPR: {(cm.fpr * 100).toFixed(1)}%</span>
          </div>
          <div className="space-y-1">
            <div className="text-[11px] font-semibold" style={{ color: 'var(--muted)' }}>Highest-Confidence Errors in Slice:</div>
            <div className="bb-table-wrap rounded border" style={{ borderColor: 'var(--border)' }}>
              <table className="bb-table text-[11px] font-mono">
                <thead>
                  <tr>
                    <th className="px-2 py-1 text-left">ID</th>
                    <th className="px-2 py-1 text-left">Slice</th>
                    <th className="px-2 py-1 text-left">Type</th>
                    <th className="px-2 py-1 text-right">p(y=1)</th>
                  </tr>
                </thead>
                <tbody>
                  {errorExamples.map((e) => (
                    <tr key={e.id} className="border-t" style={{ borderColor: 'var(--border)' }}>
                      <td className="px-2 py-1">#{e.id}</td>
                      <td className="px-2 py-1">{e.slice}/{e.tenure}</td>
                      <td className="px-2 py-1" style={{ color: e.yTrue === 1 ? 'var(--danger)' : 'var(--warn)' }}>
                        {e.yTrue === 1 ? 'FN' : 'FP'}
                      </td>
                      <td className="px-2 py-1 text-right">{e.prob.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* 2. Permutation Feature Importance + Perturbation Robustness */}
        <section className="rounded-xl border p-4 space-y-4" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div className="space-y-2.5">
            <h2 className="text-sm font-bold">2. Explainability (Permutation Importance)</h2>
            <p className="text-xs" style={{ color: 'var(--muted)' }}>
              Accuracy drop when shuffling each feature column independently (model-agnostic):
            </p>
            <div className="space-y-2">
              {importance.map((item) => (
                <div key={item.label} className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="font-medium">{item.label}</span>
                    <span className="font-mono">-{(item.drop * 100).toFixed(1)} pp</span>
                  </div>
                  <div className="h-2.5 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${Math.max(4, (item.drop / maxDrop) * 100)}%`, background: 'var(--accent)' }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="pt-3 border-t space-y-2" style={{ borderColor: 'var(--border)' }}>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold flex items-center gap-1.5">
                <ShieldCheck size={14} style={{ color: 'var(--accent)' }} /> Adversarial Perturbation Check
              </h3>
              <span className="text-[11px] font-mono">L∞ ε = {noiseEps.toFixed(2)}</span>
            </div>
            <input type="range" min={0.05} max={0.8} step={0.05} value={noiseEps} onChange={(e) => setNoiseEps(Number(e.target.value))} className="w-full" />
            <div className="text-xs px-3 py-2 rounded-lg border flex justify-between items-center" style={{ background: advFlipRate > 15 ? 'var(--warn-bg)' : 'var(--ok-bg)', borderColor: advFlipRate > 15 ? 'var(--warn)' : 'var(--ok)' }}>
              <span>Decision Flip Rate under ±{noiseEps.toFixed(2)}σ noise</span>
              <strong className="font-mono">{advFlipRate.toFixed(1)}%</strong>
            </div>
          </div>
        </section>
      </div>

      {/* 3. Slice Fairness Audit */}
      <section className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold">3. Responsible AI — Slice Fairness Audit</h2>
          <div className="flex gap-2 text-[11px] font-mono">
            <span className="px-2 py-0.5 rounded border" style={{ background: sliceAudit.dpGap > 0.15 ? 'var(--warn-bg)' : 'var(--ok-bg)', borderColor: sliceAudit.dpGap > 0.15 ? 'var(--warn)' : 'var(--ok)' }}>
              DP Gap: {(sliceAudit.dpGap * 100).toFixed(1)} pp
            </span>
            <span className="px-2 py-0.5 rounded border" style={{ background: sliceAudit.eoGap > 0.15 ? 'var(--warn-bg)' : 'var(--ok-bg)', borderColor: sliceAudit.eoGap > 0.15 ? 'var(--warn)' : 'var(--ok)' }}>
              EO (TPR) Gap: {(sliceAudit.eoGap * 100).toFixed(1)} pp
            </span>
          </div>
        </div>
        <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
          <table className="bb-table text-xs font-mono">
            <thead>
              <tr>
                <th className="px-3 py-2 text-left">Slice</th>
                <th className="px-3 py-2 text-right">N</th>
                <th className="px-3 py-2 text-right">Accuracy</th>
                <th className="px-3 py-2 text-right">Selection Rate</th>
                <th className="px-3 py-2 text-right">TPR (Recall)</th>
                <th className="px-3 py-2 text-right">FPR</th>
              </tr>
            </thead>
            <tbody>
              {sliceAudit.items.map((row) => (
                <tr key={row.name} className="border-t" style={{ borderColor: 'var(--border)' }}>
                  <td className="px-3 py-1.5 font-sans font-medium">{row.name}</td>
                  <td className="px-3 py-1.5 text-right">{row.count}</td>
                  <td className="px-3 py-1.5 text-right">{(row.acc * 100).toFixed(1)}%</td>
                  <td className="px-3 py-1.5 text-right">{(row.selRate * 100).toFixed(1)}%</td>
                  <td className="px-3 py-1.5 text-right">{(row.tpr * 100).toFixed(1)}%</td>
                  <td className="px-3 py-1.5 text-right">{(row.fpr * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
