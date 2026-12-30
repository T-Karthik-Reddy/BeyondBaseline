import React, { useState } from 'react';
import { Copy, Download, Play } from 'lucide-react';
import { generateDataset, initMlp, trainEpoch, type ActivationKind } from './mlPlaygroundEngine';
import { downloadTextFile } from '../services/computeExport';

interface AblationRow {
  name: string;
  hidden: number;
  activation: ActivationKind;
  l2: number;
  lr: number;
  meanAcc: number;
  stdAcc: number;
  meanLoss: number;
  elapsedMs: number;
}

const PRESETS: Omit<AblationRow, 'meanAcc' | 'stdAcc' | 'meanLoss' | 'elapsedMs'>[] = [
  { name: 'Small tanh (no reg)', hidden: 3, activation: 'tanh', l2: 0, lr: 0.2 },
  { name: 'Wide tanh (no reg)', hidden: 10, activation: 'tanh', l2: 0, lr: 0.25 },
  { name: 'Wide tanh + L2 (0.005)', hidden: 10, activation: 'tanh', l2: 0.005, lr: 0.25 },
  { name: 'Wide ReLU + L2 (0.005)', hidden: 10, activation: 'relu', l2: 0.005, lr: 0.25 },
];

export const AblationLab: React.FC = () => {
  const [seedsText, setSeedsText] = useState('1, 7, 42');
  const [epochs, setEpochs] = useState(80);
  const [noise, setNoise] = useState(0.18);
  const [rows, setRows] = useState<AblationRow[]>([]);
  const [copied, setCopied] = useState(false);

  const runAll = () => {
    const seeds = seedsText
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n))
      .slice(0, 8);
    const useSeeds = seeds.length > 0 ? seeds : [42];

    const out: AblationRow[] = PRESETS.map((cfg) => {
      const t0 = performance.now();
      const accs: number[] = [];
      const losses: number[] = [];
      for (const seed of useSeeds) {
        const pts = generateDataset('moons', 140, noise, seed);
        const m = initMlp(cfg.hidden, cfg.activation, seed);
        let res = { loss: 0, accuracy: 0 };
        for (let e = 0; e < epochs; e += 1) {
          res = trainEpoch(m, pts, cfg.lr, cfg.l2);
        }
        accs.push(res.accuracy);
        losses.push(res.loss);
      }
      const meanAcc = accs.reduce((a, b) => a + b, 0) / accs.length;
      const stdAcc = Math.sqrt(accs.reduce((s, v) => s + (v - meanAcc) ** 2, 0) / accs.length);
      const meanLoss = losses.reduce((a, b) => a + b, 0) / losses.length;
      return {
        ...cfg,
        meanAcc,
        stdAcc,
        meanLoss,
        elapsedMs: performance.now() - t0,
      };
    });
    setRows(out);
  };

  const toMarkdown = () => {
    const header = [
      '# BeyondBaseline Ablation Report',
      '',
      `- Dataset: Two Moons (140 rows, noise=${noise})`,
      `- Epochs: ${epochs}`,
      `- Seeds: ${seedsText}`,
      '',
      '| Config | Hidden | Act | L2 | Mean Acc | Std | Mean Loss | Time (ms) |',
      '|---|---:|---|---:|---:|---:|---:|---:|',
    ];
    const body = rows.map(
      (r) =>
        `| ${r.name} | ${r.hidden} | ${r.activation} | ${r.l2} | ${(r.meanAcc * 100).toFixed(1)}% | ±${(r.stdAcc * 100).toFixed(1)}% | ${r.meanLoss.toFixed(3)} | ${r.elapsedMs.toFixed(1)} |`
    );
    return [...header, ...body].join('\n');
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border p-4 flex flex-wrap items-end gap-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <label className="text-xs space-y-1">
          <span className="font-semibold block">Seeds (comma-separated)</span>
          <input id="ab-seeds" name="ab-seeds" type="text" value={seedsText} onChange={(e) => setSeedsText(e.target.value)} className="w-40 px-2.5 py-1.5 rounded-lg border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
        </label>
        <label className="text-xs space-y-1">
          <span className="font-semibold block">Epochs</span>
          <input id="ab-epochs" name="ab-epochs" type="number" min={10} max={250} value={epochs} onChange={(e) => setEpochs(Math.max(10, Math.min(250, Number(e.target.value) || 80)))} className="w-24 px-2.5 py-1.5 rounded-lg border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
        </label>
        <label className="text-xs space-y-1">
          <span className="font-semibold block">Noise</span>
          <input id="ab-noise" name="ab-noise" type="number" min={0.02} max={0.4} step={0.02} value={noise} onChange={(e) => setNoise(Math.max(0.02, Math.min(0.4, Number(e.target.value) || 0.18)))} className="w-24 px-2.5 py-1.5 rounded-lg border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
        </label>
        <button
          type="button"
          onClick={runAll}
          className="text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
          style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
        >
          <Play size={13} /> Run Controlled Ablations
        </button>
        {rows.length > 0 && (
          <>
            <button
              type="button"
              onClick={() => {
                void navigator.clipboard.writeText(toMarkdown());
                setCopied(true);
                setTimeout(() => setCopied(false), 1600);
              }}
              className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <Copy size={12} /> {copied ? 'Copied!' : 'Copy .md'}
            </button>
            <button
              type="button"
              onClick={() => downloadTextFile('ablation-report.md', toMarkdown(), 'text/markdown')}
              className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <Download size={12} /> Export .md
            </button>
          </>
        )}
      </div>

      {rows.length === 0 ? (
        <div className="rounded-xl border p-6 text-xs text-center" style={{ background: 'var(--surface)', borderColor: 'var(--border)', color: 'var(--muted)' }}>
          Click <strong>Run Controlled Ablations</strong> to train all 4 real MLP configurations across your seeds and generate a reproducible Markdown comparison report.
        </div>
      ) : (
        <div className="rounded-xl border overflow-x-auto" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <table className="bb-table text-xs">
            <thead>
              <tr className="text-left" style={{ color: 'var(--muted)' }}>
                <th className="px-4 py-2.5 font-semibold">Configuration</th>
                <th className="px-3 py-2.5 font-semibold">Mean Accuracy</th>
                <th className="px-3 py-2.5 font-semibold">Std Dev</th>
                <th className="px-3 py-2.5 font-semibold">Mean Loss</th>
                <th className="px-3 py-2.5 font-semibold text-right">Time</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className="border-t" style={{ borderColor: 'var(--border)' }}>
                  <th className="px-4 py-2.5 text-left font-semibold">{r.name}</th>
                  <td className="px-3 py-2.5 font-mono">
                    <div className="flex items-center gap-2">
                      <div className="w-24 h-2 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                        <div className="h-full rounded-full" style={{ width: `${Math.round(r.meanAcc * 100)}%`, background: 'var(--accent)' }} />
                      </div>
                      {(r.meanAcc * 100).toFixed(1)}%
                    </div>
                  </td>
                  <td className="px-3 py-2.5 font-mono" style={{ color: 'var(--muted)' }}>±{(r.stdAcc * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2.5 font-mono">{r.meanLoss.toFixed(3)}</td>
                  <td className="px-3 py-2.5 font-mono text-right" style={{ color: 'var(--muted)' }}>{r.elapsedMs.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
