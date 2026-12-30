import React, { useMemo, useState } from 'react';
import {
  ArrowLeft,
  Bookmark,
  CheckCircle2,
  Lightbulb,
  Play,
  XCircle,
} from 'lucide-react';
import type { GradeResult, Problem, ProblemProgress } from '../types';
import { gradeSystemDesign } from '../engine/designGrader';
import { renderSafeMarkdown } from '../services/markdown';

interface SystemDesignViewProps {
  problem: Problem;
  progress?: ProblemProgress;
  onBack: () => void;
  onGraded: (result: GradeResult) => void;
  onToggleBookmark: () => void;
  onSaveNotes: (notes: string) => void;
}

export const SystemDesignView: React.FC<SystemDesignViewProps> = ({
  problem,
  progress,
  onBack,
  onGraded,
  onToggleBookmark,
  onSaveNotes,
}) => {
  const spec = problem.designSpec!;
  const [values, setValues] = useState<Record<string, string>>({});
  const [selectedOption, setSelectedOption] = useState('');
  const [result, setResult] = useState<GradeResult | null>(null);
  const [tab, setTab] = useState<'statement' | 'hints' | 'editorial' | 'notes'>('statement');

  const statementHtml = useMemo(() => renderSafeMarkdown(problem.statement), [problem.statement]);
  const hintsHtml = useMemo(() => renderSafeMarkdown(problem.hints), [problem.hints]);
  const editorialHtml = useMemo(() => renderSafeMarkdown(problem.editorial), [problem.editorial]);

  const handleGrade = () => {
    const res = gradeSystemDesign(spec, values, selectedOption);
    setResult(res);
    onGraded(res);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 py-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <ArrowLeft size={14} /> Problems
          </button>
          <div>
            <h1 className="text-lg font-bold leading-tight">{problem.title}</h1>
            <p className="text-xs" style={{ color: 'var(--muted)' }}>
              System Design · {problem.domain} · {problem.difficulty} · Instant local capacity grader
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleBookmark}
            className="text-xs px-2.5 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{
              background: progress?.bookmarked ? 'var(--accent-soft)' : 'var(--surface)',
              borderColor: progress?.bookmarked ? 'var(--accent)' : 'var(--border)',
              color: progress?.bookmarked ? 'var(--accent)' : 'var(--text)',
            }}
          >
            <Bookmark size={13} fill={progress?.bookmarked ? 'currentColor' : 'none'} />
            {progress?.bookmarked ? 'Saved' : 'Bookmark'}
          </button>
          <button
            type="button"
            onClick={handleGrade}
            className="text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={14} /> Grade Capacity Math
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Spec / Hints / Editorial / Notes */}
        <div className="lg:col-span-5 rounded-xl border overflow-hidden flex flex-col" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div className="flex border-b px-2 overflow-x-auto" style={{ borderColor: 'var(--border)' }} role="tablist" aria-label="System design info tabs">
            {(['statement', 'hints', 'editorial', 'notes'] as const).map((t) => (
              <button
                key={t}
                type="button"
                role="tab"
                aria-selected={tab === t}
                onClick={() => setTab(t)}
                className="bb-tab text-xs font-medium px-3 py-2.5 capitalize cursor-pointer"
              >
                {t}
              </button>
            ))}
          </div>
          <div className="p-4 flex-1 overflow-y-auto max-h-[70vh]">
            {tab === 'statement' && (
              <>
                <div className="bb-prose" dangerouslySetInnerHTML={{ __html: statementHtml }} />
                <div className="mt-4 pt-4 border-t" style={{ borderColor: 'var(--border)' }}>
                  <h3 className="text-xs font-semibold uppercase tracking-wide mb-2" style={{ color: 'var(--muted)' }}>
                    Given Workload Assumptions
                  </h3>
                  <dl className="grid grid-cols-1 gap-1.5 text-xs">
                    {spec.assumptions.map((a) => (
                      <div key={a.label} className="flex justify-between gap-2 px-2.5 py-1.5 rounded-lg" style={{ background: 'var(--surface-2)' }}>
                        <dt style={{ color: 'var(--muted)' }}>{a.label}</dt>
                        <dd className="font-semibold font-mono">{a.value}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              </>
            )}
            {tab === 'hints' && <div className="bb-prose" dangerouslySetInnerHTML={{ __html: hintsHtml }} />}
            {tab === 'editorial' && <div className="bb-prose" dangerouslySetInnerHTML={{ __html: editorialHtml }} />}
            {tab === 'notes' && (
              <textarea
                rows={12}
                value={progress?.notes || ''}
                onChange={(e) => onSaveNotes(e.target.value)}
                placeholder="Write back-of-the-envelope calculations or trade-off notes (auto-saved locally)..."
                className="w-full p-3 rounded-lg border text-xs font-mono"
                style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
              />
            )}
          </div>
        </div>

        {/* Right: Quantitative Worksheet + Grading Breakdown */}
        <div className="lg:col-span-7 space-y-4">
          {result && (
            <div
              className="rounded-xl border p-4 space-y-1"
              style={{
                background: result.passed ? 'var(--ok-bg)' : 'var(--warn-bg)',
                borderColor: result.passed ? 'var(--ok)' : 'var(--warn)',
              }}
            >
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold" style={{ color: result.passed ? 'var(--ok)' : 'var(--warn)' }}>
                  {result.passed ? 'Capacity Design Verified!' : 'Some estimates need tuning'}
                </span>
                <span className="text-xs font-mono font-bold">Score: {result.score}/100</span>
              </div>
              <p className="text-xs">{result.summary}</p>
            </div>
          )}

          <div className="rounded-xl border p-5 space-y-4" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
            <h2 className="text-sm font-semibold">Quantitative Capacity Worksheet</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {spec.fields.map((field) => {
                const chk = result?.checks.find((c) => c.id === field.id);
                return (
                  <label key={field.id} className="space-y-1 text-xs block">
                    <span className="font-medium flex items-center justify-between gap-2">
                      <span>{field.label}</span>
                      <span className="font-mono text-[11px]" style={{ color: 'var(--muted)' }}>
                        ±{field.tolerance_pct}%
                      </span>
                    </span>
                    <div className="flex items-center rounded-lg border overflow-hidden" style={{ borderColor: chk ? (chk.passed ? 'var(--ok)' : 'var(--danger)') : 'var(--border)' }}>
                      <input
                        id={`design-${field.id}`}
                        name={field.id}
                        type="number"
                        step="any"
                        placeholder="0.00"
                        value={values[field.id] || ''}
                        onChange={(e) => setValues({ ...values, [field.id]: e.target.value })}
                        className="flex-1 px-3 py-2 text-xs font-mono bg-transparent outline-none"
                      />
                      <span className="px-2.5 py-2 text-[11px] font-mono border-l" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}>
                        {field.unit}
                      </span>
                    </div>
                    {chk && (
                      <p className="text-[11px] flex items-start gap-1" style={{ color: chk.passed ? 'var(--ok)' : 'var(--danger)' }}>
                        {chk.passed ? <CheckCircle2 size={12} className="shrink-0 mt-0.5" /> : <XCircle size={12} className="shrink-0 mt-0.5" />}
                        {chk.message}
                      </p>
                    )}
                  </label>
                );
              })}
            </div>

            <div className="pt-4 border-t space-y-2.5" style={{ borderColor: 'var(--border)' }}>
              <h3 className="text-sm font-semibold flex items-center gap-1.5">
                <Lightbulb size={15} style={{ color: 'var(--accent)' }} />
                Mid-Session Architecture Trade-Off
              </h3>
              <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                {spec.tradeoff_question.prompt}
              </p>
              <div className="space-y-2">
                {spec.tradeoff_question.options.map((opt) => (
                  <label
                    key={opt.id}
                    className="flex items-start gap-2.5 p-3 rounded-lg border text-xs cursor-pointer"
                    style={{
                      background: selectedOption === opt.id ? 'var(--accent-soft)' : 'var(--surface)',
                      borderColor: selectedOption === opt.id ? 'var(--accent)' : 'var(--border)',
                    }}
                  >
                    <input
                      id={`tradeoff-${opt.id}`}
                      type="radio"
                      name="tradeoff"
                      checked={selectedOption === opt.id}
                      onChange={() => setSelectedOption(opt.id)}
                      className="mt-0.5"
                    />
                    <span>{opt.label}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
