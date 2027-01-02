import React from 'react';
import { AlertTriangle, CheckCircle2, MinusCircle, XCircle } from 'lucide-react';
import type { ComparisonColumn, ComparisonTable } from '../types';

type Values = ComparisonTable['rows'][number]['values'];

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const show = (v: number | null, digits = 2) => (v === null ? '—' : v.toFixed(digits));
const signed = (v: number | null, digits = 2) => (v === null ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(digits)}`);

const BarCell: React.FC<{ value: number | null; max: number; digits?: number }> = ({ value, max, digits }) => (
  <div className="flex items-center gap-2 min-w-[150px]">
    <div className="flex-1 h-2" aria-hidden="true">
      <div
        className="h-full rounded-r"
        style={{ width: `${max > 0 ? Math.min(100, Math.max(0, ((value ?? 0) / max) * 100)) : 0}%`, background: 'var(--accent)' }}
      />
    </div>
    <span className="tabular-nums w-10 text-right">{show(value, digits)}</span>
  </div>
);

const IntervalCell: React.FC<{ column: ComparisonColumn; values: Values; reach: number }> = ({ column, values, reach }) => {
  const mid = num(values[column.key]);
  const low = num(values[column.low ?? '']);
  const high = num(values[column.high ?? '']);
  const w = 170;
  const x = (v: number) => w / 2 + (v / reach) * (w / 2 - 8);
  const range = `${signed(low, column.digits)} to ${signed(high, column.digits)}`;
  return (
    <div className="flex items-center gap-2" title={`${signed(mid, column.digits)}, 95% interval ${range}`}>
      <svg width={w} height={22} viewBox={`0 0 ${w} 22`} className="shrink-0" aria-hidden="true">
        <line x1={w / 2} x2={w / 2} y1={0} y2={22} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="4 3" />
        {low !== null && high !== null && (
          <line x1={x(low)} x2={x(high)} y1={11} y2={11} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
        )}
        {mid !== null && <circle cx={x(mid)} cy={11} r={4.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />}
      </svg>
      <span className="tabular-nums whitespace-nowrap">
        {signed(mid, column.digits)}
        <span className="block text-[10.5px]" style={{ color: 'var(--muted)' }}>{range}</span>
      </span>
    </div>
  );
};

const VERDICT_ICONS: Record<string, React.ReactNode> = {
  better: <CheckCircle2 size={13} style={{ color: 'var(--ok)' }} />,
  worse: <XCircle size={13} style={{ color: 'var(--danger)' }} />,
  needed: <CheckCircle2 size={13} style={{ color: 'var(--ok)' }} />,
  harmful: <XCircle size={13} style={{ color: 'var(--danger)' }} />,
  unclear: <MinusCircle size={13} style={{ color: 'var(--muted)' }} />,
};

/** The learner's own comparison, side by side. Built from what their code returned. */
export const ComparisonView: React.FC<{ table: ComparisonTable }> = ({ table }) => {
  const column = (key: string) => table.rows.map((r) => num(r.values[key]) ?? 0);
  const cell = (c: ComparisonColumn, values: Values) => {
    if (c.kind === 'bar') return <BarCell value={num(values[c.key])} max={c.max ?? Math.max(...column(c.key))} digits={c.digits} />;
    if (c.kind === 'interval') {
      const reach = Math.max(1e-9, ...[c.low ?? '', c.high ?? '', c.key].flatMap(column).map(Math.abs));
      return <IntervalCell column={c} values={values} reach={reach} />;
    }
    if (c.kind === 'text') {
      const text = String(values[c.key] ?? '—');
      return <span className="inline-flex items-center gap-1.5">{VERDICT_ICONS[text]} {text}</span>;
    }
    const v = num(values[c.key]);
    const over = c.limit !== undefined && v !== null && v > c.limit;
    return (
      <span className="tabular-nums inline-flex items-center gap-1.5 whitespace-nowrap">
        {show(v, c.digits)}
        {over && (
          <span className="inline-flex items-center gap-1 text-[10.5px] font-semibold" style={{ color: 'var(--danger)' }}>
            <AlertTriangle size={11} /> limit {c.limit}
          </span>
        )}
      </span>
    );
  };

  return (
    <div className="space-y-2">
      <p className="text-xs">
        {table.note ?? <>Your code chose <strong>{table.chosen ?? 'no model'}</strong>.</>}
      </p>
      <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }} tabIndex={0} role="region" aria-label="Results">
        <table className="bb-table text-xs">
          <thead>
            <tr className="text-left" style={{ color: 'var(--muted)' }}>
              <th className="px-3 py-2 font-semibold">{table.row_label ?? 'Model'}</th>
              {table.columns.map((c) => <th key={c.key} className="px-3 py-2 font-semibold">{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row) => {
              const chosen = row.name === table.chosen;
              return (
                <tr key={row.name} style={{ background: chosen ? 'var(--accent-soft)' : undefined }}>
                  <th className="px-3 py-2 text-left font-semibold whitespace-nowrap">
                    {row.name}
                    {chosen && <span className="bb-chip ml-2" style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}>chosen</span>}
                  </th>
                  {table.columns.map((c) => <td key={c.key} className="px-3 py-2">{cell(c, row.values)}</td>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
