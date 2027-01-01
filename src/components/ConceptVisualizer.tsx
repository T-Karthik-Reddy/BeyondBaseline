import React, { useMemo, useState } from 'react';
import type { VisualizerKind } from '../types';

const LABELS: Record<VisualizerKind, string> = {
  'gradient-flow': 'Gradient Flow Across Layers',
  'bias-variance': 'Bias–Variance Tradeoff',
  'loss-landscape': 'Learning Rate & Loss Landscape',
  'pr-threshold': 'Precision–Recall Threshold',
  'token-boundaries': 'Subword Token Boundaries',
};

export const ConceptVisualizer: React.FC<{ kind: VisualizerKind; compact?: boolean }> = ({
  kind,
  compact = false,
}) => {
  const [param, setParam] = useState(kind === 'gradient-flow' ? 0.65 : kind === 'loss-landscape' ? 0.35 : 0.5);
  const [depth, setDepth] = useState(8);
  const [sampleText, setSampleText] = useState('transformer_attention=softmax(QK^T/sqrt(d))');

  const gradientBars = useMemo(() => {
    const out: number[] = [];
    let g = 1.0;
    for (let i = 0; i < depth; i++) {
      g *= param;
      out.push(Math.min(4, g));
    }
    return out;
  }, [param, depth]);

  const bvPoints = useMemo(() => {
    const pts: { x: number; bias2: number; var_: number; total: number }[] = [];
    for (let i = 1; i <= 12; i++) {
      const c = i / 12;
      const bias2 = 0.85 * Math.pow(1 - c, 2.1);
      const var_ = 0.72 * Math.pow(c, 2.2);
      pts.push({ x: c, bias2, var_, total: bias2 + var_ + 0.08 });
    }
    return pts;
  }, []);

  const lrPath = useMemo(() => {
    // 1D quadratic J(w) = 0.5 * w^2 with GD step w <- w - lr * w
    const lr = 0.08 + param * 2.05;
    let w = -3.6;
    const pts: { w: number; loss: number }[] = [{ w, loss: 0.5 * w * w }];
    for (let i = 0; i < 8; i++) {
      w = w - lr * w;
      pts.push({ w: Math.max(-4.2, Math.min(4.2, w)), loss: Math.min(9, 0.5 * w * w) });
    }
    return { lr, pts };
  }, [param]);

  const prMetrics = useMemo(() => {
    const t = param;
    const tp = Math.round(100 * Math.pow(1 - t, 0.75));
    const fp = Math.round(140 * Math.pow(1 - t, 2.1));
    const fn = 100 - tp;
    const precision = tp + fp === 0 ? 1 : tp / (tp + fp);
    const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
    const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
    return { t, tp, fp, fn, precision, recall, f1 };
  }, [param]);

  const tokens = useMemo(() => {
    return sampleText.match(/[A-Za-z]+|\d+|[^A-Za-z0-9\s]|\s+/g) || [];
  }, [sampleText]);

  return (
    <div
      className={`rounded-xl border ${compact ? 'p-3' : 'p-4'} space-y-3`}
      style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-bold">{LABELS[kind]}</span>
        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border" style={{ borderColor: 'var(--border)', color: 'var(--muted)' }}>
          Interactive Concept Widget
        </span>
      </div>

      {kind === 'gradient-flow' && (
        <div className="space-y-2">
          <div className="flex flex-wrap gap-3 text-[11px]">
            <label className="flex items-center gap-1.5">
              Weight×Act gain: <span className="font-mono font-bold">{param.toFixed(2)}</span>
              <input type="range" min={0.2} max={1.45} step={0.05} value={param} onChange={(e) => setParam(Number(e.target.value))} />
            </label>
            <label className="flex items-center gap-1.5">
              Layers: <span className="font-mono font-bold">{depth}</span>
              <input type="range" min={4} max={16} step={1} value={depth} onChange={(e) => setDepth(Number(e.target.value))} />
            </label>
          </div>
          <svg viewBox="0 0 320 96" className="w-full h-24" role="img" aria-label="Gradient norm bar chart">
            <line x1="16" y1="78" x2="310" y2="78" stroke="var(--border)" />
            {gradientBars.map((g, i) => {
              const bw = Math.max(8, 280 / gradientBars.length - 4);
              const x = 20 + i * (280 / gradientBars.length);
              const h = Math.min(68, Math.max(2, (g / 2.2) * 68));
              const fill = g < 0.08 ? 'var(--warn)' : g > 1.8 ? 'var(--danger)' : 'var(--accent)';
              return (
                <g key={i}>
                  <rect x={x} y={78 - h} width={bw} height={h} rx="2" fill={fill} opacity={0.85} />
                  <text x={x + bw / 2} y={91} fontSize="8" textAnchor="middle" fill="var(--muted)">L{i + 1}</text>
                </g>
              );
            })}
          </svg>
          <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
            Final layer gradient factor: <strong className="font-mono">{Math.pow(param, depth).toExponential(2)}</strong>
            {Math.pow(param, depth) < 0.05 ? ' — Vanishing gradients!' : Math.pow(param, depth) > 5 ? ' — Exploding gradients!' : ' — Healthy magnitude.'}
          </p>
        </div>
      )}

      {kind === 'bias-variance' && (
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-[11px]">
            Model complexity: <span className="font-mono font-bold">{(param * 100).toFixed(0)}%</span>
            <input type="range" min={0.08} max={0.95} step={0.02} value={param} onChange={(e) => setParam(Number(e.target.value))} />
          </label>
          <svg viewBox="0 0 320 110" className="w-full h-28" role="img" aria-label="Bias variance tradeoff chart">
            <line x1="20" y1="92" x2="306" y2="92" stroke="var(--border)" />
            <line x1="20" y1="10" x2="20" y2="92" stroke="var(--border)" />
            {(['bias2', 'var_', 'total'] as const).map((key) => {
              const d = bvPoints
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${20 + p.x * 280} ${92 - Math.min(1, p[key]) * 78}`)
                .join(' ');
              const stroke = key === 'bias2' ? 'var(--warn)' : key === 'var_' ? 'var(--danger)' : 'var(--accent)';
              return <path key={key} d={d} fill="none" stroke={stroke} strokeWidth={key === 'total' ? 2.4 : 1.6} />;
            })}
            <line x1={20 + param * 280} y1="12" x2={20 + param * 280} y2="92" stroke="var(--text)" strokeDasharray="3 3" opacity={0.6} />
            <text x="24" y="105" fontSize="8" fill="var(--muted)">Simple (High Bias)</text>
            <text x="304" y="105" fontSize="8" textAnchor="end" fill="var(--muted)">Complex (High Variance)</text>
          </svg>
        </div>
      )}

      {kind === 'loss-landscape' && (
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-[11px]">
            Step size (η): <span className="font-mono font-bold">{lrPath.lr.toFixed(2)}</span>
            <input type="range" min={0} max={1} step={0.02} value={param} onChange={(e) => setParam(Number(e.target.value))} />
          </label>
          <svg viewBox="0 0 320 110" className="w-full h-28" role="img" aria-label="Gradient descent trajectory on quadratic loss">
            <path
              d={Array.from({ length: 41 }, (_, i) => {
                const w = -4 + (i / 40) * 8;
                const x = 160 + w * 32;
                const y = 96 - Math.min(8, 0.5 * w * w) * 10.5;
                return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
              }).join(' ')}
              fill="none"
              stroke="var(--muted)"
              strokeWidth={1.5}
              opacity={0.6}
            />
            {lrPath.pts.map((p, i) => {
              const x = 160 + p.w * 32;
              const y = 96 - Math.min(8, p.loss) * 10.5;
              const nx = i + 1 < lrPath.pts.length ? 160 + lrPath.pts[i + 1].w * 32 : x;
              const ny = i + 1 < lrPath.pts.length ? 96 - Math.min(8, lrPath.pts[i + 1].loss) * 10.5 : y;
              return (
                <g key={i}>
                  {i + 1 < lrPath.pts.length && <line x1={x} y1={y} x2={nx} y2={ny} stroke="var(--accent)" strokeWidth={1.5} />}
                  <circle cx={x} cy={y} r={3} fill={lrPath.lr > 2 ? 'var(--danger)' : 'var(--accent)'} />
                </g>
              );
            })}
          </svg>
          <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
            {lrPath.lr > 2 ? 'Overshooting and diverging (η > 2/λ_max)!' : lrPath.lr > 1.1 ? 'Oscillating across the valley.' : 'Converging smoothly toward the minimum.'}
          </p>
        </div>
      )}

      {kind === 'pr-threshold' && (
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-[11px]">
            Decision Threshold: <span className="font-mono font-bold">{prMetrics.t.toFixed(2)}</span>
            <input type="range" min={0.05} max={0.95} step={0.02} value={param} onChange={(e) => setParam(Number(e.target.value))} />
          </label>
          <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
            <div className="p-2 rounded-lg border" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <div style={{ color: 'var(--muted)' }}>Precision</div>
              <div className="font-mono font-bold text-sm">{(prMetrics.precision * 100).toFixed(1)}%</div>
            </div>
            <div className="p-2 rounded-lg border" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <div style={{ color: 'var(--muted)' }}>Recall</div>
              <div className="font-mono font-bold text-sm">{(prMetrics.recall * 100).toFixed(1)}%</div>
            </div>
            <div className="p-2 rounded-lg border" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <div style={{ color: 'var(--muted)' }}>F1 Score</div>
              <div className="font-mono font-bold text-sm" style={{ color: 'var(--accent)' }}>{prMetrics.f1.toFixed(3)}</div>
            </div>
          </div>
          <p className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
            TP={prMetrics.tp} · FP={prMetrics.fp} · FN={prMetrics.fn}
          </p>
        </div>
      )}

      {kind === 'token-boundaries' && (
        <div className="space-y-2">
          <input
            type="text"
            value={sampleText}
            onChange={(e) => setSampleText(e.target.value)}
            aria-label="Sample text to tokenize"
            className="w-full px-2.5 py-1.5 rounded-lg border text-xs font-mono"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          />
          <div className="flex flex-wrap gap-1">
            {tokens.map((tok, i) => (
              <span
                key={i}
                className="text-[11px] font-mono px-1.5 py-0.5 rounded border"
                style={{
                  background: i % 2 === 0 ? 'var(--accent-soft)' : 'var(--surface)',
                  borderColor: 'var(--border)',
                }}
              >
                {tok === ' ' ? '␣' : tok}
              </span>
            ))}
          </div>
          <p className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
            {tokens.length} regex pre-tokens (illustrating whitespace/punctuation splits before BPE merges).
          </p>
        </div>
      )}
    </div>
  );
};
