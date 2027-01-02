import React from 'react';
import type { ParetoConfig } from '../types';

const MONO_FONT = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";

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
  const w = 420;
  const h = 280;
  const cx = w / 2;
  const cy = h / 2 + 4;
  const maxR = 74;
  const n = Math.max(3, data.length);

  const angleFor = (i: number) => (Math.PI * 2 * i) / n - Math.PI / 2;
  const pointFor = (i: number, r: number) => {
    const a = angleFor(i);
    return [cx + Math.cos(a) * r, cy + Math.sin(a) * r] as const;
  };

  const rings = [0.25, 0.5, 0.75, 1.0];
  const polyPoints = data
    .map((d, i) => pointFor(i, Math.max(6, (d.value / 100) * maxR)).join(','))
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full max-w-[420px] mx-auto"
      role="img"
      aria-label="Skill proficiency radar chart"
    >
      {rings.map((lvl) => {
        const pts = data.map((_, i) => pointFor(i, maxR * lvl).join(',')).join(' ');
        return (
          <polygon
            key={lvl}
            points={pts}
            fill="none"
            stroke="var(--border)"
            strokeWidth={lvl === 1 ? 1 : 0.75}
            strokeDasharray={lvl === 1 ? undefined : '2 3'}
          />
        );
      })}
      {data.map((_, i) => {
        const [x, y] = pointFor(i, maxR);
        return <line key={i} x1={cx} y1={cy} x2={x} y2={y} stroke="var(--border)" strokeWidth={0.75} />;
      })}
      <polygon
        points={polyPoints}
        fill="color-mix(in srgb, var(--accent) 16%, transparent)"
        stroke="var(--accent)"
        strokeWidth={1.5}
      />
      {data.map((d, i) => {
        const [px, py] = pointFor(i, Math.max(6, (d.value / 100) * maxR));
        const [lx, ly] = pointFor(i, maxR + 28);
        const anchor = Math.abs(lx - cx) < 18 ? 'middle' : lx > cx ? 'start' : 'end';
        const shortLabel = SHORT_DOMAIN_LABELS[d.label] || d.label;
        return (
          <g key={d.label}>
            <circle cx={px} cy={py} r={3} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1} />
            <text
              x={lx}
              y={ly - 6}
              textAnchor={anchor}
              dominantBaseline="middle"
              fontSize="12"
              fill="var(--text)"
              fontWeight="500"
            >
              {shortLabel}
            </text>
            <text
              x={lx}
              y={ly + 9}
              textAnchor={anchor}
              dominantBaseline="middle"
              fontSize="12"
              fill="var(--muted)"
              fontWeight="500"
              style={{ fontFamily: MONO_FONT, fontVariantNumeric: 'tabular-nums' }}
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
  const w = 500;
  const h = 256;
  const pad = { top: 26, right: 24, bottom: 44, left: 56 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;
  const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
  const scale = (v: number) => (config.xLog ? Math.log10(v) : v);

  const xFor = (v: number) =>
    pad.left +
    ((scale(clamp(v, config.xMin, config.xMax)) - scale(config.xMin)) / (scale(config.xMax) - scale(config.xMin))) * iw;
  const yFor = (v: number) =>
    pad.top + ih - ((clamp(v, config.yMin, config.yMax) - config.yMin) / (config.yMax - config.yMin)) * ih;

  const colorFor = (pt: ParetoPoint) => {
    if (pt.isUser) return 'var(--accent)';
    if (pt.tier === 'gold' || pt.tier === 'pass') return 'var(--ok)';
    if (pt.tier === 'reference') return 'var(--text-2)';
    return 'var(--muted)';
  };

  const hasUserPoint = points.some((p) => p.isUser);
  const goldW = Math.max(0, xFor(config.goldXMax) - pad.left);
  const goldH = Math.max(0, yFor(config.goldYMin) - pad.top);

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full"
      role="img"
      aria-label={`${config.yLabel} against ${config.xLabel}: ${points.map((p) => `${p.label} ${tick(p.y)} at ${tick(p.x)}`).join(', ')}`}
    >
      {/* Plot frame */}
      <rect
        x={pad.left}
        y={pad.top}
        width={iw}
        height={ih}
        fill="var(--surface)"
        stroke="var(--border)"
        strokeWidth={1}
      />

      {/* Gold Zone */}
      <rect
        x={pad.left}
        y={pad.top}
        width={goldW}
        height={goldH}
        fill="color-mix(in srgb, var(--ok) 9%, transparent)"
        stroke="var(--ok)"
        strokeDasharray="4 3"
        strokeWidth={1}
      />
      <text
        x={pad.left}
        y={pad.top - 9}
        fontSize="12"
        fill="var(--ok)"
        fontWeight="600"
        style={{ fontFamily: MONO_FONT, fontVariantNumeric: 'tabular-nums' }}
      >
        GOLD ZONE: ≥ {config.goldYMin} &amp; ≤ {config.goldXMax}
      </text>

      {/* Horizontal gridlines & Y ticks */}
      {axisTicks(config.yMin, config.yMax, false).map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={yFor(v)} x2={w - pad.right} y2={yFor(v)} stroke="var(--border)" strokeWidth={0.75} />
          <text
            x={pad.left - 8}
            y={yFor(v)}
            textAnchor="end"
            dominantBaseline="middle"
            fontSize="12"
            fill="var(--muted)"
            style={{ fontFamily: MONO_FONT, fontVariantNumeric: 'tabular-nums' }}
          >
            {v.toFixed(2)}
          </text>
        </g>
      ))}

      {/* Vertical gridlines & X ticks */}
      {axisTicks(config.xMin, config.xMax, Boolean(config.xLog)).map((v) => (
        <g key={v}>
          <line
            x1={xFor(v)}
            y1={pad.top}
            x2={xFor(v)}
            y2={h - pad.bottom}
            stroke="var(--border)"
            strokeWidth={0.75}
            strokeDasharray="2 3"
          />
          <text
            x={xFor(v)}
            y={h - pad.bottom + 16}
            textAnchor="middle"
            fontSize="12"
            fill="var(--muted)"
            style={{ fontFamily: MONO_FONT, fontVariantNumeric: 'tabular-nums' }}
          >
            {tick(v)}
          </text>
        </g>
      ))}

      {/* Axis labels */}
      <text x={pad.left + iw / 2} y={h - 8} textAnchor="middle" fontSize="12" fill="var(--text)" fontWeight="500">
        {config.xLabel} (lower is better ←)
      </text>
      <text
        x={14}
        y={pad.top + ih / 2}
        textAnchor="middle"
        fontSize="12"
        fill="var(--text)"
        fontWeight="500"
        transform={`rotate(-90 14 ${pad.top + ih / 2})`}
      >
        {config.yLabel} (higher ↑)
      </text>

      {/* Data points */}
      {points.map((pt) => {
        const cx = xFor(pt.x);
        const cy = yFor(pt.y);
        const nearRightEdge = cx > w - 130;
        const nearGoldRight = Math.abs(cx - xFor(config.goldXMax)) < 56 && cy < yFor(config.goldYMin) + 14;
        const anchorLeft = nearRightEdge || (pt.tier === 'reference' && nearGoldRight);
        const labelY = pt.isUser ? cy + 16 : cy < pad.top + 20 ? cy + 16 : cy - 8;
        return (
          <g key={pt.id}>
            <circle
              cx={cx}
              cy={cy}
              r={pt.isUser ? 6.5 : 4.5}
              fill={colorFor(pt)}
              stroke={pt.isUser ? 'var(--text)' : 'var(--surface)'}
              strokeWidth={pt.isUser ? 2 : 1.5}
            />
            <text
              x={cx + (anchorLeft ? -10 : 10)}
              y={labelY}
              textAnchor={anchorLeft ? 'end' : 'start'}
              fontSize="12"
              fill={pt.isUser ? 'var(--accent)' : 'var(--text)'}
              fontWeight={pt.isUser ? '700' : '500'}
              style={{ fontFamily: pt.isUser ? MONO_FONT : undefined }}
            >
              {pt.label}
            </text>
          </g>
        );
      })}

      {/* Honest empty state when no user run has been plotted */}
      {!hasUserPoint && (
        <g>
          <rect
            x={pad.left + iw / 2 - 168}
            y={pad.top + ih / 2 - 15}
            width={336}
            height={30}
            rx={4}
            fill="var(--surface)"
            stroke="var(--border)"
            strokeWidth={1}
          />
          <text
            x={pad.left + iw / 2}
            y={pad.top + ih / 2 + 1}
            textAnchor="middle"
            dominantBaseline="middle"
            fontSize="12"
            fill="var(--muted)"
            fontWeight="500"
          >
            No runs yet — your first submission plots here
          </text>
        </g>
      )}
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
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span style={{ color: 'var(--muted)' }}>{label}</span>
        <span className="font-mono font-semibold tabular-nums" style={{ color: 'var(--text)' }}>
          {value}/{max} ({pct}%)
        </span>
      </div>
      <div className="h-[4px] rounded-[1px] overflow-hidden" style={{ background: 'var(--surface-2)' }}>
        <div
          className="h-full rounded-[1px] transition-all duration-150"
          style={{ width: `${pct}%`, background: color }}
        />
      </div>
    </div>
  );
};
