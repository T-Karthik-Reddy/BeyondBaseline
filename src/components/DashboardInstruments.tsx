import React, { useMemo } from 'react';
import type { Difficulty, ProblemProgress, ProblemSummary } from '../types';

const DIFF_ORDER: { key: Difficulty; label: string; colorVar: string; weight: number }[] = [
  { key: 'easy', label: 'Easy', colorVar: 'var(--diff-easy)', weight: 400 },
  { key: 'medium', label: 'Medium', colorVar: 'var(--diff-medium)', weight: 500 },
  { key: 'hard', label: 'Hard', colorVar: 'var(--diff-hard)', weight: 600 },
  { key: 'expert', label: 'Expert', colorVar: 'var(--diff-expert)', weight: 700 },
];

export const DifficultyRing: React.FC<{
  problems: ProblemSummary[];
  progressMap: Record<string, ProblemProgress>;
}> = ({ problems, progressMap }) => {
  const stats = useMemo(() => {
    const rows = DIFF_ORDER.map((d) => {
      const list = problems.filter((p) => p.difficulty === d.key);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      return { ...d, solved, total: list.length };
    });
    const total = problems.length;
    const solved = rows.reduce((acc, r) => acc + r.solved, 0);
    const attempted = problems.filter((p) => progressMap[p.slug]?.status === 'attempted').length;
    return { rows, solved, total, attempted };
  }, [problems, progressMap]);

  const size = 128;
  const stroke = 10;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;

  // Build stacked segments for solved problems by difficulty
  let offset = 0;
  const segments = stats.rows.map((r) => {
    const frac = stats.total > 0 ? r.solved / stats.total : 0;
    const len = frac * circumference;
    const seg = { ...r, len, dashOffset: -offset };
    offset += len;
    return seg;
  });

  return (
    <div className="bb-card p-5 flex flex-col gap-4 h-full">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-[14px] font-semibold">Progress by difficulty</h2>
        <span className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
          {stats.attempted} attempted
        </span>
      </div>

      <div className="flex flex-col sm:flex-row items-center gap-6 flex-1">
        <div className="relative shrink-0" style={{ width: size, height: size }}>
          <svg
            width={size}
            height={size}
            viewBox={`0 0 ${size} ${size}`}
            role="img"
            aria-label={`${stats.solved} of ${stats.total} problems solved`}
          >
            <circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              fill="none"
              stroke="var(--surface-2)"
              strokeWidth={stroke}
            />
            {segments.map(
              (seg) =>
                seg.len > 0 && (
                  <circle
                    key={seg.key}
                    cx={size / 2}
                    cy={size / 2}
                    r={radius}
                    fill="none"
                    stroke={seg.colorVar}
                    strokeWidth={stroke}
                    strokeDasharray={`${seg.len} ${circumference}`}
                    strokeDashoffset={seg.dashOffset}
                    strokeLinecap="butt"
                    transform={`rotate(-90 ${size / 2} ${size / 2})`}
                  />
                )
            )}
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
            <span className="font-mono text-[20px] font-semibold leading-none tabular-nums">
              {stats.solved}
            </span>
            <span className="font-mono text-xs mt-1 tabular-nums" style={{ color: 'var(--muted)' }}>
              / {stats.total}
            </span>
          </div>
        </div>

        <div className="flex-1 w-full space-y-3">
          {stats.rows.map((r) => {
            const pct = r.total > 0 ? Math.round((r.solved / r.total) * 100) : 0;
            return (
              <div key={r.key} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span style={{ color: r.colorVar, fontWeight: r.weight }}>{r.label}</span>
                  <span className="font-mono tabular-nums" style={{ color: 'var(--text-2)' }}>
                    {r.solved} / {r.total}
                    <span className="ml-2" style={{ color: 'var(--muted)' }}>
                      {pct}%
                    </span>
                  </span>
                </div>
                <div className="h-[4px] w-full rounded-[1px] overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                  <div
                    className="h-full"
                    style={{
                      width: `${pct}%`,
                      background: r.colorVar,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

const toLocalIsoDate = (d: Date): string => {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
};

const heatClassFor = (count: number): string => {
  if (count <= 0) return 'bb-heat-0';
  if (count === 1) return 'bb-heat-1';
  if (count <= 3) return 'bb-heat-2';
  if (count <= 5) return 'bb-heat-3';
  return 'bb-heat-4';
};

export const SubmissionHeatmap: React.FC<{
  entries: { timestamp: string }[];
  weeks?: number;
}> = ({ entries, weeks = 52 }) => {
  const model = useMemo(() => {
    const counts = new Map<string, number>();
    for (const e of entries) {
      const parsed = new Date(e.timestamp);
      if (Number.isNaN(parsed.getTime())) continue;
      const key = toLocalIsoDate(parsed);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }

    const today = new Date();
    const todayNoon = new Date(today.getFullYear(), today.getMonth(), today.getDate(), 12);
    // Align grid end to Saturday of current week so columns are Sun..Sat
    const endDay = new Date(todayNoon);
    endDay.setDate(endDay.getDate() + (6 - endDay.getDay()));

    const totalDays = weeks * 7;
    const startDay = new Date(endDay);
    startDay.setDate(startDay.getDate() - (totalDays - 1));

    const columns: { date: Date; key: string; count: number; future: boolean }[][] = [];
    const monthLabels: { col: number; label: string }[] = [];
    let lastMonth = -1;
    let activeDays = 0;
    let totalEvents = 0;
    let maxStreak = 0;
    let currentRun = 0;

    for (let w = 0; w < weeks; w += 1) {
      const col: { date: Date; key: string; count: number; future: boolean }[] = [];
      for (let d = 0; d < 7; d += 1) {
        const cur = new Date(startDay);
        cur.setDate(startDay.getDate() + w * 7 + d);
        const key = toLocalIsoDate(cur);
        const future = cur.getTime() > todayNoon.getTime();
        const count = future ? 0 : (counts.get(key) ?? 0);
        if (!future) {
          if (count > 0) {
            activeDays += 1;
            totalEvents += count;
            currentRun += 1;
            if (currentRun > maxStreak) maxStreak = currentRun;
          } else {
            currentRun = 0;
          }
        }
        if (d === 0) {
          const m = cur.getMonth();
          if (m !== lastMonth) {
            lastMonth = m;
            monthLabels.push({
              col: w,
              label: cur.toLocaleString('en-US', { month: 'short' }),
            });
          }
        }
        col.push({ date: cur, key, count, future });
      }
      columns.push(col);
    }

    return { columns, monthLabels, activeDays, totalEvents, maxStreak };
  }, [entries, weeks]);

  return (
    <div className="bb-card p-5 flex flex-col gap-4 h-full">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[14px] font-semibold">Activity ({weeks} weeks)</h2>
        <div className="flex items-center gap-4 text-xs font-mono tabular-nums" style={{ color: 'var(--muted)' }}>
          <span>
            <strong style={{ color: 'var(--text)' }}>{model.activeDays}</strong> active days
          </span>
          <span>
            <strong style={{ color: 'var(--text)' }}>{model.maxStreak}</strong> max streak
          </span>
          <span>
            <strong style={{ color: 'var(--text)' }}>{model.totalEvents}</strong> events
          </span>
        </div>
      </div>

      <div className="overflow-x-auto pb-1">
        <div className="inline-flex flex-col gap-1 min-w-max">
          {/* Month labels */}
          <div className="flex gap-[3px] h-4 relative">
            {model.columns.map((_, wIdx) => {
              const found = model.monthLabels.find((m) => m.col === wIdx);
              return (
                <div key={wIdx} className="w-[10px] shrink-0 relative">
                  {found && (
                    <span
                      className="text-xs absolute left-0 top-0 whitespace-nowrap leading-none"
                      style={{ color: 'var(--muted)' }}
                    >
                      {found.label}
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          {/* Grid */}
          <div className="flex gap-[3px]" role="grid" aria-label="Submission and drill activity heatmap">
            {model.columns.map((col, wIdx) => (
              <div key={wIdx} className="flex flex-col gap-[3px]" role="row">
                {col.map((cell) => {
                  const dateLabel = cell.date.toLocaleDateString('en-US', {
                    month: 'short',
                    day: 'numeric',
                    year: 'numeric',
                  });
                  const label = cell.future
                    ? `${dateLabel}: upcoming`
                    : `${dateLabel}: ${cell.count} ${cell.count === 1 ? 'activity' : 'activities'}`;
                  return (
                    <span
                      key={cell.key}
                      role="gridcell"
                      aria-label={label}
                      title={label}
                      className={`w-[10px] h-[10px] rounded-[2px] block ${cell.future ? '' : heatClassFor(cell.count)}`}
                      style={
                        cell.future
                          ? { border: '1px solid var(--border)', opacity: 0.35 }
                          : { border: '1px solid color-mix(in srgb, var(--border) 60%, transparent)' }
                      }
                    />
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 text-xs mt-auto" style={{ color: 'var(--muted)' }}>
        <span>
          {model.totalEvents === 0
            ? 'No local submissions or passed drills recorded yet.'
            : 'Computed locally from submissions and passed drills.'}
        </span>
        <div className="flex items-center gap-1 shrink-0" aria-hidden="true">
          <span className="mr-1">Less</span>
          {[0, 1, 2, 3, 4].map((lvl) => (
            <span
              key={lvl}
              className={`w-[10px] h-[10px] rounded-[2px] bb-heat-${lvl}`}
              style={{ border: '1px solid color-mix(in srgb, var(--border) 60%, transparent)' }}
            />
          ))}
          <span className="ml-1">More</span>
        </div>
      </div>
    </div>
  );
};
