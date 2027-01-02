import React, { useState } from 'react';
import { Database, RefreshCw } from 'lucide-react';
import type { DataPreviewResult, Problem } from '../types';
import { engine } from '../engine/engineClient';

interface DataPreviewTabProps {
  problem: Problem;
  files: Record<string, string>;
  pyodideIndexUrl: string;
}

export const hasDataset = (problem: Problem): boolean =>
  Boolean(problem.dataset_preview?.sample_code || 'data_gen.py' in problem.workspace);

export const DataPreviewTab: React.FC<DataPreviewTabProps> = ({
  problem,
  files,
  pyodideIndexUrl,
}) => {
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState('');
  const [preview, setPreview] = useState<DataPreviewResult | null>(null);

  const loadPreview = async () => {
    setLoading(true);
    setStatus('Sampling dataset inside Worker A...');
    const res = await engine.previewData(problem, files, pyodideIndexUrl, (_p, d) => setStatus(d));
    setPreview(res);
    setLoading(false);
  };

  if (!hasDataset(problem)) {
    return (
      <div className="p-4 rounded-xl border text-xs space-y-1.5" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)', color: 'var(--muted)' }}>
        <div className="font-semibold flex items-center gap-1.5" style={{ color: 'var(--text)' }}>
          <Database size={14} /> No Tabular Dataset Attached
        </div>
        <p>This problem generates small synthetic tensors or test sequences directly inside its grading harness.</p>
      </div>
    );
  }

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span style={{ color: 'var(--muted)' }}>
          {preview?.ok ? `Shape: ${preview.shape[0]} rows × ${preview.shape[1]} cols (showing first ${preview.rows.length})` : 'Inspect sample rows, types, and missing rates.'}
        </span>
        <button
          type="button"
          disabled={loading}
          onClick={loadPreview}
          className="text-xs font-semibold px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
        >
          <RefreshCw size={12} className={loading ? 'animate-spin' : ''} />
          {preview ? 'Refresh Preview' : 'Load Sample Preview'}
        </button>
      </div>

      {loading && <p className="font-mono text-[11px]" style={{ color: 'var(--muted)' }}>{status}</p>}

      {preview && !preview.ok && (
        <div className="p-3 rounded-lg border text-[11px] font-mono" style={{ background: 'var(--danger-bg)', borderColor: 'var(--danger)', color: 'var(--danger)' }}>
          {preview.error || 'Could not generate dataset preview.'}
        </div>
      )}

      {preview?.ok && preview.columns.length > 0 && (
        <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
          <table className="bb-table text-[11px] font-mono">
            <thead>
              <tr>
                {preview.columns.map((c) => (
                  <th key={c} className="px-2.5 py-2 text-left whitespace-nowrap">
                    <div className="font-semibold">{c}</div>
                    <div className="font-normal opacity-70">
                      {preview.dtypes[c] || 'any'}
                      {preview.missingPct[c] ? ` · ${preview.missingPct[c].toFixed(1)}% null` : ''}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.rows.map((row, ri) => (
                <tr key={ri} className="border-t" style={{ borderColor: 'var(--border)' }}>
                  {preview.columns.map((c) => {
                    const val = row[c];
                    return (
                      <td key={c} className="px-2.5 py-1.5 whitespace-nowrap">
                        {val === null || val === undefined ? 'NULL' : String(val)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
