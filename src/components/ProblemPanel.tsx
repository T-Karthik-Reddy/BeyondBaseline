import React, { useMemo } from 'react';
import { BookOpen, Lightbulb, MessagesSquare, NotebookPen, Tag } from 'lucide-react';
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

      <div className="bb-sections">
        {sections}
        {hints.map((hint, i) => (
          <Section key={i} title={hint.heading} icon={<Lightbulb size={15} />}>
            <div className="bb-prose" dangerouslySetInnerHTML={hint.body} />
          </Section>
        ))}
        <Section title="Topics" icon={<Tag size={15} />}>
          <div className="flex flex-wrap gap-1.5">
            {problem.tags.map((tag) => <span key={tag} className="bb-chip bb-chip-plain">{tag}</span>)}
          </div>
        </Section>
        <Section title="Editorial" icon={<BookOpen size={15} />}>
          <div className="space-y-4">
            <div className="bb-prose" dangerouslySetInnerHTML={markdown(problem.editorial)} />
            {problem.visualizer && <ConceptVisualizer kind={problem.visualizer} compact />}
          </div>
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
