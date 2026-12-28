import React from 'react';

interface RadarDatum {
  label: string;
  value: number; // 0 to 100
  solved: number;
  total: number;
}

const SHORT_DOMAIN_LABELS: Record<string, string> = {
  'ML Fundamentals': 'ML Fund.',
  'Deep Learning': 'Deep Learning',
  'Generative AI & LLMs': 'GenAI & LLMs',
  'RAG Engineering': 'RAG Eng.',
  'Data Science & Engineering': 'Data Eng.',
  'MLOps & Deployment': 'MLOps',
  'ML System Design': 'System Design',
};

export const SkillRadarChart: React.FC<{ data: RadarDatum[] }> = ({ data }) => {
  const w = 360;
  const h = 246;
  const cx = w / 2;
  const cy = h / 2 + 4;
  const maxR = 70;
  const n = Math.max(3, data.length);

  const angleFor = (i: number) => (Math.PI * 2 * i) / n - Math.PI / 2;
  const pointFor = (i: number, r: number) => {
    const a = angleFor(i);
    return [cx + Math.cos(a) * r, cy + Math.sin(a) * r] as const;
  };

  const rings = [0.25, 0.5, 0.75, 1.0];
  const polyPoints = data
    .map((d, i) => pointFor(i, Math.max(8, (d.value / 100) * maxR)).join(','))
    .join(' ');

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[360px] mx-auto" role="img" aria-label="Skill proficiency radar chart">
      {rings.map((lvl) => {
        const pts = data.map((_, i) => pointFor(i, maxR * lvl).join(',')).join(' ');
        return (
          <polygon
            key={lvl}
            points={pts}
            fill="none"
            stroke="var(--border)"
            strokeWidth={lvl === 1 ? 1.2 : 0.8}
            strokeDasharray={lvl === 1 ? undefined : '2 3'}
          />
        );
      })}
      {data.map((_, i) => {
        const [x, y] = pointFor(i, maxR);
        return <line key={i} x1={cx} y1={cy} x2={x} y2={y} stroke="var(--border)" strokeWidth={0.8} />;
      })}
      <polygon
        points={polyPoints}
        fill="color-mix(in srgb, var(--accent) 22%, transparent)"
        stroke="var(--accent)"
        strokeWidth={2}
      />
      {data.map((d, i) => {
        const [px, py] = pointFor(i, Math.max(8, (d.value / 100) * maxR));
        const [lx, ly] = pointFor(i, maxR + 22);
        const anchor = Math.abs(lx - cx) < 16 ? 'middle' : lx > cx ? 'start' : 'end';
        const shortLabel = SHORT_DOMAIN_LABELS[d.label] || d.label;
        return (
          <g key={d.label}>
            <circle cx={px} cy={py} r={3.5} fill="var(--accent)" />
            <text
              x={lx}
              y={ly - 4}
              textAnchor={anchor}
              dominantBaseline="middle"
              fontSize="10"
              fill="var(--muted)"
              fontWeight="500"
            >
              {shortLabel}
            </text>
            <text
              x={lx}
              y={ly + 8}
              textAnchor={anchor}
              dominantBaseline="middle"
              fontSize="9"
              fill="var(--text)"
              fontWeight="600"
            >
              {d.solved}/{d.total}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export interface ParetoPoint {
  id: string;
  label: string;
  f1: number;
  sizeKb: number;
  latencyRatio: number;
  tier: 'gold' | 'pass' | 'baseline' | 'reference';
  isUser?: boolean;
}

export const ParetoScatterChart: React.FC<{ points: ParetoPoint[] }> = ({ points }) => {
  const w = 460;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 38, left: 48 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;

  // X: log scale size KB [0.3, 300], Y: F1 [0.55, 0.96]
  const minLog = Math.log10(0.3);
  const maxLog = Math.log10(300);
  const xFor = (kb: number) =>
    pad.left + ((Math.log10(Math.min(300, Math.max(0.3, kb))) - minLog) / (maxLog - minLog)) * iw;
  const yFor = (f1: number) =>
    pad.top + ih - ((Math.min(0.96, Math.max(0.55, f1)) - 0.55) / (0.96 - 0.55)) * ih;

  const colorFor = (tier: ParetoPoint['tier']) => {
    if (tier === 'gold') return 'var(--gold)';
    if (tier === 'pass') return 'var(--ok)';
    if (tier === 'reference') return 'var(--accent)';
    return 'var(--muted)';
  };

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label="Pareto frontier scatter chart comparing F1 score against model size">
      {/* Gold zone highlight */}
      <rect
        x={pad.left}
        y={pad.top}
        width={xFor(25) - pad.left}
        height={yFor(0.86) - pad.top}
        fill="color-mix(in srgb, var(--gold) 12%, transparent)"
        stroke="var(--gold)"
        strokeDasharray="3 3"
        strokeWidth={1}
      />
      <text x={pad.left + 6} y={pad.top + 12} fontSize="9.5" fill="var(--gold)" fontWeight="600">
        Gold Zone (F1≥0.86, ≤25 KB)
      </text>

      {/* Grid lines */}
      {[0.6, 0.7, 0.8, 0.86, 0.92].map((f) => (
        <g key={f}>
          <line x1={pad.left} y1={yFor(f)} x2={w - pad.right} y2={yFor(f)} stroke="var(--border)" strokeWidth={0.8} />
          <text x={pad.left - 8} y={yFor(f)} textAnchor="end" dominantBaseline="middle" fontSize="9.5" fill="var(--muted)">
            {f.toFixed(2)}
          </text>
        </g>
      ))}
      {[0.5, 1, 5, 25, 100, 250].map((kb) => (
        <g key={kb}>
          <line x1={xFor(kb)} y1={pad.top} x2={xFor(kb)} y2={h - pad.bottom} stroke="var(--border)" strokeWidth={0.7} strokeDasharray="2 3" />
          <text x={xFor(kb)} y={h - pad.bottom + 14} textAnchor="middle" fontSize="9.5" fill="var(--muted)">
            {kb < 1 ? kb : `${kb}`}
          </text>
        </g>
      ))}

      {/* Axes labels */}
      <text x={pad.left + iw / 2} y={h - 6} textAnchor="middle" fontSize="10" fill="var(--text)" fontWeight="500">
        Serialized Model Size (KB, log scale · lower is better ←)
      </text>
      <text
        x={13}
        y={pad.top + ih / 2}
        textAnchor="middle"
        fontSize="10"
        fill="var(--text)"
        fontWeight="500"
        transform={`rotate(-90 13 ${pad.top + ih / 2})`}
      >
        F1 Score (higher ↑)
      </text>

      {/* Points */}
      {points.map((pt) => {
        const cx = xFor(pt.sizeKb);
        const cy = yFor(pt.f1);
        const r = pt.isUser ? 7.5 : 5.5;
        return (
          <g key={pt.id}>
            <circle
              cx={cx}
              cy={cy}
              r={r}
              fill={colorFor(pt.tier)}
              stroke={pt.isUser ? 'var(--text)' : 'var(--surface)'}
              strokeWidth={pt.isUser ? 2 : 1.5}
              opacity={0.92}
            />
            <text
              x={cx + (cx > w - 120 ? -10 : 10)}
              y={pt.id === 'ref-poly' ? cy - 8 : cy + 3}
              textAnchor={cx > w - 120 ? 'end' : 'start'}
              fontSize="9.5"
              fill="var(--text)"
              fontWeight={pt.isUser ? '700' : '500'}
            >
              {pt.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const ProgressBar: React.FC<{ value: number; max: number; label: string }> = ({ value, max, label }) => {
  const pct = max > 0 ? Math.round((100 * value) / max) : 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span style={{ color: 'var(--muted)' }}>{label}</span>
        <span className="font-semibold tabular-nums">
          {value}/{max} ({pct}%)
        </span>
      </div>
      <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, background: 'var(--accent)' }}
        />
      </div>
    </div>
  );
};
