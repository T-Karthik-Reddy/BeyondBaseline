import React, { useMemo } from 'react';
import { ArrowRight, CheckCircle2, Compass, Layers } from 'lucide-react';
import type { ProblemProgress, ProblemSummary } from '../types';

interface CurriculumDomain {
  id: string;
  label: string;
  blueprintTopics: number;
  prereqs: string[];
  recommendedOrder: number;
}

const BLUEPRINT_DOMAINS: CurriculumDomain[] = [
  { id: 'Math & Statistics', label: 'Math & Statistics', blueprintTopics: 16, prereqs: [], recommendedOrder: 1 },
  { id: 'ML Fundamentals', label: 'ML Fundamentals', blueprintTopics: 20, prereqs: ['Math & Statistics'], recommendedOrder: 2 },
  { id: 'Data Science & Engineering', label: 'Data Science & Engineering', blueprintTopics: 16, prereqs: ['Math & Statistics'], recommendedOrder: 3 },
  { id: 'Deep Learning', label: 'Deep Learning', blueprintTopics: 18, prereqs: ['ML Fundamentals'], recommendedOrder: 4 },
  { id: 'Computer Vision', label: 'Computer Vision', blueprintTopics: 16, prereqs: ['Deep Learning'], recommendedOrder: 5 },
  { id: 'Generative AI & LLMs', label: 'Generative AI & LLMs', blueprintTopics: 22, prereqs: ['Deep Learning'], recommendedOrder: 6 },
  { id: 'RAG Engineering', label: 'RAG Engineering', blueprintTopics: 16, prereqs: ['Generative AI & LLMs'], recommendedOrder: 7 },
  { id: 'AI Agents', label: 'AI Agents', blueprintTopics: 16, prereqs: ['Generative AI & LLMs'], recommendedOrder: 8 },
  { id: 'MLOps & Deployment', label: 'MLOps & Deployment', blueprintTopics: 15, prereqs: ['Data Science & Engineering', 'Deep Learning'], recommendedOrder: 9 },
  { id: 'ML System Design', label: 'ML System Design', blueprintTopics: 15, prereqs: ['MLOps & Deployment', 'RAG Engineering'], recommendedOrder: 10 },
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
    const rows = BLUEPRINT_DOMAINS.map((d) => {
      const matching = problems.filter((p) => p.domain.toLowerCase() === d.label.toLowerCase());
      const solved = matching.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      const sims = matching.filter((p) => p.track === 'simulator').length;
      const experts = matching.filter((p) => p.difficulty === 'expert').length;
      const coveragePct = Math.min(100, Math.round((100 * matching.length) / d.blueprintTopics));
      return { ...d, matching, solved, sims, experts, coveragePct };
    });
    const unmapped = problems.filter(
      (p) => !BLUEPRINT_DOMAINS.some((d) => d.label.toLowerCase() === p.domain.toLowerCase())
    );
    return { totalBlueprint, rows, unmapped };
  }, [problems, progressMap]);

  return (
    <div className="max-w-7xl mx-auto px-4 py-6 space-y-5">
      <div className="space-y-1">
        <h1 className="text-xl font-bold flex items-center gap-2">
          <Compass size={20} style={{ color: 'var(--accent)' }} /> Curriculum &amp; Honest Topic Coverage
        </h1>
        <p className="text-sm" style={{ color: 'var(--muted)' }}>
          Maps every built problem against the Blueprint&apos;s {stats.totalBlueprint}-topic syllabus with prerequisite ordering. Counts are real and computed live — no inflated proficiency floors.
        </p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
        <div className="rounded-xl border p-3.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div style={{ color: 'var(--muted)' }}>Total Built Problems</div>
          <div className="text-xl font-bold font-mono mt-0.5">{problems.length}</div>
        </div>
        <div className="rounded-xl border p-3.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div style={{ color: 'var(--muted)' }}>Flight Simulators</div>
          <div className="text-xl font-bold font-mono mt-0.5">{problems.filter((p) => p.track === 'simulator').length}</div>
        </div>
        <div className="rounded-xl border p-3.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div style={{ color: 'var(--muted)' }}>Expert Tier</div>
          <div className="text-xl font-bold font-mono mt-0.5">{problems.filter((p) => p.difficulty === 'expert').length}</div>
        </div>
        <div className="rounded-xl border p-3.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <div style={{ color: 'var(--muted)' }}>Blueprint Topics</div>
          <div className="text-xl font-bold font-mono mt-0.5">{stats.totalBlueprint}</div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {stats.rows.map((row) => (
          <section
            key={row.id}
            className="rounded-xl border p-4 space-y-2.5 flex flex-col justify-between"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <div className="space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
                      Stage {row.recommendedOrder}
                    </span>
                    <h2 className="text-sm font-bold">{row.label}</h2>
                  </div>
                  <p className="text-[11px] mt-1" style={{ color: 'var(--muted)' }}>
                    {row.prereqs.length > 0 ? `Prerequisites: ${row.prereqs.join(' → ')}` : 'Entry foundation (no prerequisites)'}
                  </p>
                </div>
                <span className="text-xs font-mono shrink-0" style={{ color: 'var(--muted)' }}>
                  {row.solved}/{row.matching.length} solved
                </span>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
                  <span>{row.matching.length} built vs {row.blueprintTopics} blueprint topics</span>
                  <span>{row.coveragePct}%</span>
                </div>
                <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--surface-2)' }}>
                  <div className="h-full rounded-full" style={{ width: `${Math.max(row.matching.length > 0 ? 4 : 0, row.coveragePct)}%`, background: 'var(--accent)' }} />
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5 text-[10.5px] font-mono" style={{ color: 'var(--muted)' }}>
                <span className="px-2 py-0.5 rounded border" style={{ borderColor: 'var(--border)' }}>
                  <Layers size={10} className="inline mr-1" />{row.sims} simulators
                </span>
                {row.experts > 0 && (
                  <span className="px-2 py-0.5 rounded border" style={{ borderColor: 'var(--accent)', color: 'var(--accent)' }}>
                    {row.experts} expert
                  </span>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
              <button
                type="button"
                onClick={() => onSelectDomain(row.label)}
                className="text-xs font-semibold flex items-center gap-1 cursor-pointer"
                style={{ color: 'var(--accent)' }}
              >
                Browse domain <ArrowRight size={12} />
              </button>
              {row.matching.find((p) => progressMap[p.slug]?.status !== 'solved') && (
                <button
                  type="button"
                  onClick={() => onOpenProblem(row.matching.find((p) => progressMap[p.slug]?.status !== 'solved')!.slug)}
                  className="text-[11px] font-medium px-2.5 py-1 rounded border cursor-pointer truncate max-w-[220px]"
                  style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                >
                  Next: {row.matching.find((p) => progressMap[p.slug]?.status !== 'solved')!.title}
                </button>
              )}
              {row.matching.length > 0 && row.solved === row.matching.length && (
                <span className="text-[11px] font-semibold flex items-center gap-1" style={{ color: 'var(--ok)' }}>
                  <CheckCircle2 size={12} /> Complete
                </span>
              )}
            </div>
          </section>
        ))}
      </div>

      {stats.unmapped.length > 0 && (
        <div className="rounded-xl border p-3.5 text-xs" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}>
          Additional specialized problems ({stats.unmapped.length}): {stats.unmapped.map((p) => p.title).join(', ')}
        </div>
      )}
    </div>
  );
};
