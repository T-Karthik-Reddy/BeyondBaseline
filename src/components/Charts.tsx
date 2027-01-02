import React from 'react';
import type { ParetoConfig } from '../types';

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
  x: number;
  y: number;
  tier: 'gold' | 'pass' | 'baseline' | 'reference';
  isUser?: boolean;
}

function axisTicks(min: number, max: number, log: boolean): number[] {
  if (log) {
    const ticks: number[] = [];
    for (let p = Math.floor(Math.log10(min)); p <= Math.ceil(Math.log10(max)); p += 1) {
      for (const m of [1, 3]) ticks.push(m * 10 ** p);
    }
    return ticks.filter((t) => t >= min && t <= max);
  }
  return Array.from({ length: 5 }, (_, i) => min + ((max - min) * i) / 4);
}

const tick = (v: number) => String(Number(v.toPrecision(2)));

export const ParetoScatterChart: React.FC<{ points: ParetoPoint[]; config: ParetoConfig }> = ({ points, config }) => {
  const w = 460;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 38, left: 48 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;
  const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
  const scale = (v: number) => (config.xLog ? Math.log10(v) : v);

  const xFor = (v: number) =>
    pad.left +
    ((scale(clamp(v, config.xMin, config.xMax)) - scale(config.xMin)) / (scale(config.xMax) - scale(config.xMin))) * iw;
  const yFor = (v: number) =>
    pad.top + ih - ((clamp(v, config.yMin, config.yMax) - config.yMin) / (config.yMax - config.yMin)) * ih;

  const colorFor = (tier: ParetoPoint['tier']) => {
    if (tier === 'gold') return 'var(--gold)';
    if (tier === 'pass') return 'var(--ok)';
    if (tier === 'reference') return 'var(--accent)';
    return 'var(--muted)';
  };

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full"
      role="img"
      aria-label={`${config.yLabel} against ${config.xLabel}: ${points.map((p) => `${p.label} ${tick(p.y)} at ${tick(p.x)}`).join(', ')}`}
    >
      <rect
        x={pad.left}
        y={pad.top}
        width={xFor(config.goldXMax) - pad.left}
        height={yFor(config.goldYMin) - pad.top}
        fill="color-mix(in srgb, var(--gold) 12%, transparent)"
        stroke="var(--gold)"
        strokeDasharray="3 3"
        strokeWidth={1}
      />
      <text x={pad.left + 6} y={pad.top - 6} fontSize="9.5" fill="var(--gold)" fontWeight="600">
        Gold: ≥ {config.goldYMin} and ≤ {config.goldXMax}
      </text>

      {axisTicks(config.yMin, config.yMax, false).map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={yFor(v)} x2={w - pad.right} y2={yFor(v)} stroke="var(--border)" strokeWidth={0.8} />
          <text x={pad.left - 8} y={yFor(v)} textAnchor="end" dominantBaseline="middle" fontSize="9.5" fill="var(--muted)">
            {v.toFixed(2)}
          </text>
        </g>
      ))}
      {axisTicks(config.xMin, config.xMax, Boolean(config.xLog)).map((v) => (
        <g key={v}>
          <line x1={xFor(v)} y1={pad.top} x2={xFor(v)} y2={h - pad.bottom} stroke="var(--border)" strokeWidth={0.7} strokeDasharray="2 3" />
          <text x={xFor(v)} y={h - pad.bottom + 14} textAnchor="middle" fontSize="9.5" fill="var(--muted)">
            {tick(v)}
          </text>
        </g>
      ))}

      <text x={pad.left + iw / 2} y={h - 6} textAnchor="middle" fontSize="10" fill="var(--text)" fontWeight="500">
        {config.xLabel} (lower is better ←)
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
        {config.yLabel} (higher ↑)
      </text>

      {points.map((pt) => {
        const cx = xFor(pt.x);
        const cy = yFor(pt.y);
        const nearRightEdge = cx > w - 120;
        const nearGoldRight = Math.abs(cx - xFor(config.goldXMax)) < 48 && cy < yFor(config.goldYMin) + 12;
        const anchorLeft = nearRightEdge || (pt.tier === 'reference' && nearGoldRight);
        const labelY = pt.isUser ? cy + 14 : cy < pad.top + 18 ? cy + 14 : cy - 7;
        return (
          <g key={pt.id}>
            <circle
              cx={cx}
              cy={cy}
              r={pt.isUser ? 7.5 : 5.5}
              fill={colorFor(pt.tier)}
              stroke={pt.isUser ? 'var(--text)' : 'var(--surface)'}
              strokeWidth={pt.isUser ? 2 : 1.5}
              opacity={0.92}
            />
            <text
              x={cx + (anchorLeft ? -10 : 10)}
              y={labelY}
              textAnchor={anchorLeft ? 'end' : 'start'}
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

export const ProgressBar: React.FC<{ value: number; max: number; label: string; color?: string }> = ({
  value,
  max,
  label,
  color = 'var(--accent)',
}) => {
  const pct = max > 0 ? Math.round((100 * value) / max) : 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span style={{ color: 'var(--muted)' }}>{label}</span>
        <span className="font-semibold tabular-nums">
          {value}/{max} ({pct}%)
        </span>
      </div>
      <div className="h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, background: color }}
        />
      </div>
    </div>
  );
};
