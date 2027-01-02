import React, { useMemo } from 'react';
import { BookOpen, Lightbulb, Lock, MessagesSquare, NotebookPen, Tag } from 'lucide-react';
import type { Problem, ProblemProgress } from '../types';
import { renderSafeMarkdown } from '../services/markdown';
import { ConceptVisualizer } from './ConceptVisualizer';
import { Solutions, type SolutionPatch } from './Solutions';
import { DifficultyChip, Section, TrackChip } from './Ui';

interface ProblemPanelProps {
  problem: Problem;
  files: Record<string, string>;
  progress?: ProblemProgress;
  onSaveNotes: (notes: string) => void;
  onSaveSolutions: (patch: SolutionPatch) => void;
  onRevealHint?: (hintIndex: number) => void;
  onGiveUpEditorial?: () => void;
  /** Shown right under the problem text. */
  afterStatement?: React.ReactNode;
  /** Extra headings for this kind of problem, placed before the hints. */
  sections?: React.ReactNode;
}

const markdown = (source: string) => ({ __html: renderSafeMarkdown(source) });

/** The problem text, with everything else below it as headings that open in place. */
export const ProblemPanel: React.FC<ProblemPanelProps> = ({
  problem,
  files,
  progress,
  onSaveNotes,
  onSaveSolutions,
  onRevealHint,
  onGiveUpEditorial,
  afterStatement,
  sections,
}) => {
  const statement = useMemo(() => markdown(problem.statement), [problem.statement]);
  const hints = useMemo(
    () =>
      problem.hints
        .split(/^##\s+/m)
        .map((part) => part.trim())
        .filter(Boolean)
        .map((part) => {
          const [heading, ...rest] = part.split('\n');
          return { heading, body: markdown(rest.join('\n')) };
        }),
    [problem.hints]
  );
  const posts = progress?.solutions?.length ?? 0;
  const editorialUnlocked = progress?.status === 'solved' || progress?.assisted === true;
  const hintsRevealed = progress?.hintsRevealed ?? 0;

  return (
    <>
      <div className="flex flex-wrap items-center gap-1.5">
        <DifficultyChip difficulty={problem.difficulty} />
        <TrackChip track={problem.track} />
        <span className="text-[11px]" style={{ color: 'var(--muted)' }}>
          {problem.domain} · about {problem.estimated_minutes} min
        </span>
      </div>
      <div className="bb-prose" dangerouslySetInnerHTML={statement} />
      {afterStatement}
      {problem.track !== 'design' && (
        <p
          className="text-[11px] leading-snug px-2.5 py-2 rounded-lg border"
          style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--muted)' }}
        >
          Local browser practice (honour-system): grading runs client-side in your browser with no server-side hidden tests or cheat-proof leaderboard.
        </p>
      )}

      <div className="bb-sections">
        {sections}
        {hints.length > 0 && hintsRevealed > 0 && (
          <div className="text-[11px] px-1 pt-1" style={{ color: 'var(--muted)' }}>
            Hints revealed: {Math.min(hintsRevealed, hints.length)}/{hints.length}
          </div>
        )}
        {hints.map((hint, i) => (
          <Section
            key={i}
            title={hint.heading}
            icon={<Lightbulb size={15} />}
            onToggle={(open) => {
              if (open) onRevealHint?.(i + 1);
            }}
          >
            <div className="bb-prose" dangerouslySetInnerHTML={hint.body} />
          </Section>
        ))}
        <Section title="Topics" icon={<Tag size={15} />}>
          <div className="flex flex-wrap gap-1.5">
            {problem.tags.map((tag) => <span key={tag} className="bb-chip bb-chip-plain">{tag}</span>)}
          </div>
        </Section>
        <Section
          title="Editorial"
          icon={editorialUnlocked ? <BookOpen size={15} /> : <Lock size={15} />}
          badge={progress?.assisted && progress?.status !== 'solved' ? 'Assisted' : undefined}
        >
          {editorialUnlocked ? (
            <div className="space-y-4">
              <div className="bb-prose" dangerouslySetInnerHTML={markdown(problem.editorial)} />
              {problem.visualizer && <ConceptVisualizer kind={problem.visualizer} compact />}
            </div>
          ) : (
            <div
              className="p-3.5 rounded-xl border space-y-3 text-xs"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <p className="leading-relaxed" style={{ color: 'var(--muted)' }}>
                The official editorial is locked until you solve this problem or choose to view it with assistance (which marks this problem as <strong>assisted</strong> in your progress record).
              </p>
              <button
                type="button"
                onClick={() => {
                  if (confirm('Reveal the official editorial? This will mark the problem as assisted in your progress record.')) {
                    onGiveUpEditorial?.();
                  }
                }}
                className="text-xs font-semibold px-3 py-1.5 rounded-lg border cursor-pointer"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)', color: 'var(--text)' }}
              >
                Give up &amp; reveal editorial
              </button>
            </div>
          )}
        </Section>
        <Section title="Solutions" icon={<MessagesSquare size={15} />} badge={posts || undefined}>
          <Solutions problem={problem} files={files} progress={progress} onChange={onSaveSolutions} />
        </Section>
        <Section title="Notes" icon={<NotebookPen size={15} />}>
          <textarea
            rows={8}
            aria-label="Notes"
            value={progress?.notes || ''}
            onChange={(e) => onSaveNotes(e.target.value)}
            placeholder="Only for you. Saved as you type."
            className="bb-input font-mono"
          />
        </Section>
      </div>
    </>
  );
};
