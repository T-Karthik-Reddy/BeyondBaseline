import React, { useMemo } from 'react';
import { ArrowRight, CheckCircle2, Compass } from 'lucide-react';
import type { ProblemProgress, ProblemSummary } from '../types';

interface CurriculumDomain {
  id: string;
  label: string;
  shortLabel: string;
  blueprintTopics: number;
  prereqs: string[];
  recommendedOrder: number;
}

const BLUEPRINT_DOMAINS: CurriculumDomain[] = [
  { id: 'Math & Statistics', label: 'Math & Statistics', shortLabel: 'Math & Stats', blueprintTopics: 16, prereqs: [], recommendedOrder: 1 },
  { id: 'ML Fundamentals', label: 'ML Fundamentals', shortLabel: 'ML Fund.', blueprintTopics: 20, prereqs: ['Math & Statistics'], recommendedOrder: 2 },
  { id: 'Data Science & Engineering', label: 'Data Science & Engineering', shortLabel: 'Data Eng.', blueprintTopics: 16, prereqs: ['Math & Statistics'], recommendedOrder: 3 },
  { id: 'Deep Learning', label: 'Deep Learning', shortLabel: 'Deep Learning', blueprintTopics: 18, prereqs: ['ML Fundamentals'], recommendedOrder: 4 },
  { id: 'Computer Vision', label: 'Computer Vision', shortLabel: 'Vision', blueprintTopics: 16, prereqs: ['Deep Learning'], recommendedOrder: 5 },
  { id: 'Generative AI & LLMs', label: 'Generative AI & LLMs', shortLabel: 'GenAI & LLMs', blueprintTopics: 22, prereqs: ['Deep Learning'], recommendedOrder: 6 },
  { id: 'RAG Engineering', label: 'RAG Engineering', shortLabel: 'RAG', blueprintTopics: 16, prereqs: ['Generative AI & LLMs'], recommendedOrder: 7 },
  { id: 'AI Agents', label: 'AI Agents', shortLabel: 'AI Agents', blueprintTopics: 16, prereqs: ['Generative AI & LLMs'], recommendedOrder: 8 },
  { id: 'MLOps & Deployment', label: 'MLOps & Deployment', shortLabel: 'MLOps', blueprintTopics: 15, prereqs: ['Data Science & Engineering', 'Deep Learning'], recommendedOrder: 9 },
  { id: 'ML System Design', label: 'ML System Design', shortLabel: 'System Design', blueprintTopics: 15, prereqs: ['MLOps & Deployment', 'RAG Engineering'], recommendedOrder: 10 },
];

interface CurriculumViewProps {
  problems: ProblemSummary[];
  progressMap: Record<string, ProblemProgress>;
  onSelectDomain: (domain: string) => void;
  onOpenProblem: (slug: string) => void;
}

export const CurriculumView: React.FC<CurriculumViewProps> = ({
  problems,
  progressMap,
  onSelectDomain,
  onOpenProblem,
}) => {
  const stats = useMemo(() => {
    const totalBlueprint = BLUEPRINT_DOMAINS.reduce((s, d) => s + d.blueprintTopics, 0);
    const totalSolved = problems.filter((p) => progressMap[p.slug]?.status === 'solved').length;
    const totalSims = problems.filter((p) => p.track === 'simulator').length;
    const totalExperts = problems.filter((p) => p.difficulty === 'expert').length;

    const rows = BLUEPRINT_DOMAINS.map((d) => {
      const matching = problems.filter((p) => {
        const dom = p.domain.toLowerCase();
        if (dom === d.label.toLowerCase()) return true;
        // Map legacy "Classical ML" tag cleanly into ML Fundamentals so rail & syllabus match 10/10.
        if (d.label === 'ML Fundamentals' && dom === 'classical ml') return true;
        return false;
      });
      const solved = matching.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      const sims = matching.filter((p) => p.track === 'simulator').length;
      const experts = matching.filter((p) => p.difficulty === 'expert').length;
      const builtPct = Math.min(100, Math.round((100 * matching.length) / d.blueprintTopics));
      const solvedPct = matching.length > 0 ? Math.round((100 * solved) / matching.length) : 0;
      const nextUnsolved = matching.find((p) => progressMap[p.slug]?.status !== 'solved') ?? null;
      return { ...d, matching, solved, sims, experts, builtPct, solvedPct, nextUnsolved };
    });

    const unmapped = problems.filter(
      (p) =>
        p.domain.toLowerCase() !== 'classical ml' &&
        !BLUEPRINT_DOMAINS.some((d) => d.label.toLowerCase() === p.domain.toLowerCase())
    );
    return { totalBlueprint, totalSolved, totalSims, totalExperts, rows, unmapped };
  }, [problems, progressMap]);

  return (
    <div className="max-w-[1360px] mx-auto px-6 py-6 space-y-6">
      {/* Instrument header */}
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 border-b pb-4" style={{ borderColor: 'var(--border)' }}>
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider" style={{ color: 'var(--muted)' }}>
            <Compass size={14} style={{ color: 'var(--accent)' }} />
            <span>Syllabus matrix</span>
          </div>
          <h1 className="text-[20px] font-semibold tracking-tight leading-[26px]" style={{ color: 'var(--text)' }}>
            Curriculum &amp; honest topic coverage
          </h1>
          <p className="text-[13px] leading-[19px]" style={{ color: 'var(--muted)' }}>
            Maps every built problem against the {stats.totalBlueprint}-topic blueprint with prerequisite ordering. Built coverage and solved progress are tracked separately.
          </p>
        </div>
        <div className="font-mono text-xs tabular-nums shrink-0" style={{ color: 'var(--muted)' }}>
          {problems.length} built · {stats.totalSolved} solved · {stats.totalBlueprint} blueprint
        </div>
      </header>

      {/* Summary readout strip */}
      <div
        className="grid grid-cols-2 lg:grid-cols-4 border rounded-[6px] overflow-hidden"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      >
        <div className="p-4 border-b lg:border-b-0 border-r" style={{ borderColor: 'var(--border)' }}>
          <div className="bb-micro">Built vs blueprint</div>
          <div className="font-mono text-[20px] font-semibold tabular-nums mt-1" style={{ color: 'var(--text)' }}>
            {problems.length}/{stats.totalBlueprint}
          </div>
          <div className="text-xs font-mono tabular-nums mt-0.5" style={{ color: 'var(--muted)' }}>
            {stats.totalBlueprint > 0 ? Math.round((100 * problems.length) / stats.totalBlueprint) : 0}% syllabus built
          </div>
        </div>
        <div className="p-4 border-b lg:border-b-0 lg:border-r" style={{ borderColor: 'var(--border)' }}>
          <div className="bb-micro">Solved progress</div>
          <div className="font-mono text-[20px] font-semibold tabular-nums mt-1" style={{ color: 'var(--text)' }}>
            {stats.totalSolved}/{problems.length}
          </div>
          <div className="text-xs font-mono tabular-nums mt-0.5" style={{ color: 'var(--muted)' }}>
            {problems.length > 0 ? Math.round((100 * stats.totalSolved) / problems.length) : 0}% completed
          </div>
        </div>
        <div className="p-4 border-r" style={{ borderColor: 'var(--border)' }}>
          <div className="bb-micro">Flight simulators</div>
          <div className="font-mono text-[20px] font-semibold tabular-nums mt-1" style={{ color: 'var(--text)' }}>
            {stats.totalSims}
          </div>
          <div className="text-xs font-mono tabular-nums mt-0.5" style={{ color: 'var(--muted)' }}>
            Multi-constraint labs
          </div>
        </div>
        <div className="p-4">
          <div className="bb-micro">Expert tier</div>
          <div className="font-mono text-[20px] font-semibold tabular-nums mt-1" style={{ color: 'var(--text)' }}>
            {stats.totalExperts}
          </div>
          <div className="text-xs font-mono tabular-nums mt-0.5" style={{ color: 'var(--muted)' }}>
            Highest weight tier
          </div>
        </div>
      </div>

      {/* Prerequisite sequence bar */}
      <section
        className="border rounded-[6px] p-4 space-y-2.5"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
        aria-label="Recommended prerequisite sequence"
      >
        <div className="flex items-center justify-between">
          <span className="bb-micro">Prerequisite sequence</span>
          <span className="text-xs font-mono tabular-nums" style={{ color: 'var(--muted)' }}>
            10 domains · Stages 01–10
          </span>
        </div>
        <div className="flex items-center overflow-x-auto py-1">
          {stats.rows.map((row, idx) => (
            <React.Fragment key={row.id}>
              <button
                type="button"
                onClick={() => onSelectDomain(row.label)}
                className="shrink-0 flex items-center gap-1.5 px-2.5 py-1.5 border rounded-[4px] text-xs cursor-pointer transition-colors"
                style={{
                  background: row.solved > 0 ? 'var(--accent-soft)' : 'var(--surface-2)',
                  borderColor: row.solved > 0 ? 'var(--accent)' : 'var(--border)',
                  color: 'var(--text)',
                }}
              >
                <span className="font-mono font-semibold tabular-nums" style={{ color: 'var(--muted)' }}>
                  {String(row.recommendedOrder).padStart(2, '0')}
                </span>
                <span className="font-medium whitespace-nowrap">{row.shortLabel}</span>
              </button>
              {idx < stats.rows.length - 1 && (
                <svg width="20" height="12" viewBox="0 0 20 12" className="shrink-0" aria-hidden="true">
                  <line x1="0" y1="6" x2="15" y2="6" stroke="var(--border-strong)" strokeWidth="1" />
                  <polyline points="12,3 16,6 12,9" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
                </svg>
              )}
            </React.Fragment>
          ))}
        </div>
      </section>

      {/* Domain cards grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {stats.rows.map((row) => (
          <section
            key={row.id}
            className="border rounded-[6px] p-4 space-y-4 flex flex-col justify-between"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <div className="space-y-3">
              {/* Card header */}
              <div className="flex items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span
                      className="text-xs font-mono font-semibold tabular-nums px-1.5 py-0.5 border rounded-[2px]"
                      style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--text-2)' }}
                    >
                      S{String(row.recommendedOrder).padStart(2, '0')}
                    </span>
                    <h2 className="text-[14px] font-semibold leading-5" style={{ color: 'var(--text)' }}>
                      {row.label}
                    </h2>
                  </div>

                  {/* Prerequisite connector line */}
                  <div className="flex items-center gap-1.5 text-xs pl-0.5" style={{ color: 'var(--muted)' }}>
                    <span
                      className="inline-block w-3 border-l border-b h-2.5 -mt-1.5 shrink-0"
                      style={{ borderColor: 'var(--border-strong)' }}
                      aria-hidden="true"
                    />
                    {row.prereqs.length > 0 ? (
                      <span>
                        Prereq: <span style={{ color: 'var(--text-2)' }}>{row.prereqs.join(' → ')}</span>
                      </span>
                    ) : (
                      <span>Entry foundation (no prerequisites)</span>
                    )}
                  </div>
                </div>

                <div className="text-right shrink-0">
                  <div className="text-xs font-mono font-semibold tabular-nums" style={{ color: 'var(--text)' }}>
                    {row.solved}/{row.matching.length}
                  </div>
                  <div className="text-xs" style={{ color: 'var(--muted)' }}>
                    solved
                  </div>
                </div>
              </div>

              {/* Dual honest bars: Built vs Blueprint AND Solved progress */}
              <div
                className="space-y-2.5 pt-2.5 border-t"
                style={{ borderColor: 'var(--border)' }}
              >
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span style={{ color: 'var(--muted)' }}>Built vs blueprint</span>
                    <span className="font-mono tabular-nums" style={{ color: 'var(--text-2)' }}>
                      {row.matching.length}/{row.blueprintTopics} topics ({row.builtPct}%)
                    </span>
                  </div>
                  <div className="h-[4px] rounded-[1px] overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                    <div
                      className="h-full rounded-[1px]"
                      style={{ width: `${row.builtPct}%`, background: 'var(--text-2)' }}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span style={{ color: 'var(--muted)' }}>Solved progress</span>
                    <span className="font-mono tabular-nums" style={{ color: row.solved > 0 ? 'var(--accent)' : 'var(--muted)' }}>
                      {row.solved}/{row.matching.length} solved ({row.solvedPct}%)
                    </span>
                  </div>
                  <div className="h-[4px] rounded-[1px] overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                    <div
                      className="h-full rounded-[1px]"
                      style={{ width: `${row.solvedPct}%`, background: 'var(--accent)' }}
                    />
                  </div>
                </div>
              </div>

              {/* Metadata line */}
              <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums" style={{ color: 'var(--muted)' }}>
                <span>{row.sims} simulator{row.sims === 1 ? '' : 's'}</span>
                <span aria-hidden="true">·</span>
                <span style={{ color: row.experts > 0 ? 'var(--text-2)' : 'var(--muted)' }}>
                  {row.experts} expert
                </span>
                {row.matching.length === 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>No built problems yet</span>
                  </>
                )}
              </div>
            </div>

            {/* Footer actions */}
            <div
              className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t"
              style={{ borderColor: 'var(--border)' }}
            >
              <button
                type="button"
                onClick={() => onSelectDomain(row.label)}
                className="text-xs font-medium flex items-center gap-1 cursor-pointer transition-colors"
                style={{ color: 'var(--accent)' }}
              >
                Browse domain <ArrowRight size={12} />
              </button>

              {row.nextUnsolved && (
                <button
                  type="button"
                  onClick={() => onOpenProblem(row.nextUnsolved!.slug)}
                  className="text-xs font-medium px-2.5 py-1 border rounded-[4px] cursor-pointer transition-colors"
                  style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--text)' }}
                >
                  Next: {row.nextUnsolved.title}
                </button>
              )}

              {row.matching.length > 0 && row.solved === row.matching.length && (
                <span className="text-xs font-semibold flex items-center gap-1" style={{ color: 'var(--ok)' }}>
                  <CheckCircle2 size={13} /> Complete
                </span>
              )}
            </div>
          </section>
        ))}
      </div>

      {stats.unmapped.length > 0 && (
        <div
          className="border rounded-[6px] p-4 text-xs leading-5"
          style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}
        >
          <span className="font-semibold" style={{ color: 'var(--text)' }}>
            Additional specialized problems ({stats.unmapped.length}):
          </span>{' '}
          {stats.unmapped.map((p) => p.title).join(', ')}
        </div>
      )}
    </div>
  );
};
