import React, { useState } from 'react';
import { Check, Copy, PenLine, Trash2 } from 'lucide-react';
import type { PostedSolution, Problem, ProblemProgress } from '../types';
import { renderSafeMarkdown } from '../services/markdown';
import { MAX_SOLUTIONS, MAX_SOLUTION_BODY } from '../services/validate';
import { Section } from './Ui';

export type SolutionPatch = Pick<ProblemProgress, 'solutions' | 'deletedSolutions'>;

interface SolutionsProps {
  problem: Problem;
  files: Record<string, string>;
  progress?: ProblemProgress;
  onChange: (patch: SolutionPatch) => void;
}

const changedFiles = (files: Record<string, string>, starter: Record<string, string>) =>
  Object.fromEntries(Object.entries(files).filter(([name, code]) => code !== starter[name]));

function toMarkdown(post: PostedSolution): string {
  const code = Object.entries(post.files).map(([name, text]) => `**${name}**\n\n\`\`\`python\n${text.trimEnd()}\n\`\`\``);
  return [`# ${post.title}`, post.body, ...code].filter(Boolean).join('\n\n') + '\n';
}

const CodeFiles: React.FC<{ files: Record<string, string> }> = ({ files }) => (
  <>
    {Object.entries(files).map(([name, code]) => (
      <figure key={name} className="bb-prose space-y-1">
        <figcaption className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>{name}</figcaption>
        <pre className="text-[11.5px] max-h-96 overflow-auto" tabIndex={0}><code>{code}</code></pre>
      </figure>
    ))}
  </>
);

const Post: React.FC<{ post: PostedSolution; onDelete: () => void }> = ({ post, onDelete }) => {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(toMarkdown(post));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // The browser refused clipboard access. Nothing was copied, so the label stays as it is.
    }
  };
  return (
    <Section title={post.title} badge={new Date(post.postedAt).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })}>
      <div className="space-y-3">
        {post.body && <div className="bb-prose" dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(post.body) }} />}
        <CodeFiles files={post.files} />
        <div className="flex gap-2">
          <button type="button" onClick={() => void copy()} className="bb-btn">
            {copied ? <Check size={13} /> : <Copy size={13} />} {copied ? 'Copied' : 'Copy as Markdown'}
          </button>
          <button
            type="button"
            onClick={() => confirm(`Delete "${post.title}"?`) && onDelete()}
            className="bb-btn"
            style={{ color: 'var(--danger)' }}
          >
            <Trash2 size={13} /> Delete
          </button>
        </div>
      </div>
    </Section>
  );
};

/** Write-ups of your own solutions, plus the official one. */
export const Solutions: React.FC<SolutionsProps> = ({ problem, files, progress, onChange }) => {
  const [writing, setWriting] = useState(false);
  const [title, setTitle] = useState('');
  const [body, setBody] = useState('');
  const [withCode, setWithCode] = useState(true);

  const posts = progress?.solutions ?? [];
  const solved = progress?.status === 'solved';
  const code = changedFiles(files, problem.workspace);
  const hasCode = Object.keys(code).length > 0;
  const official = changedFiles(problem.referenceFiles, problem.workspace);
  const ready = title.trim() !== '' && (body.trim() !== '' || (withCode && hasCode));

  const publish = (e: React.FormEvent) => {
    e.preventDefault();
    if (!ready) return;
    const post: PostedSolution = {
      id: `s${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
      title: title.trim().slice(0, 120),
      body: body.trim(),
      files: withCode ? code : {},
      score: progress?.bestScore ?? 0,
      postedAt: new Date().toISOString(),
    };
    onChange({ solutions: [post, ...posts] });
    setTitle('');
    setBody('');
    setWriting(false);
  };

  return (
    <div className="space-y-3 text-xs">
      {writing ? (
        <form onSubmit={publish} className="space-y-2">
          <input
            autoFocus
            aria-label="Title"
            placeholder="Title, for example: One pass with a running maximum"
            maxLength={120}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            className="bb-input"
          />
          <textarea
            rows={7}
            aria-label="Explanation"
            placeholder="Explain your approach. Markdown works here."
            maxLength={MAX_SOLUTION_BODY}
            value={body}
            onChange={(e) => setBody(e.target.value)}
            className="bb-input font-mono"
          />
          {hasCode && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={withCode} onChange={(e) => setWithCode(e.target.checked)} />
              Include my current code ({Object.keys(code).join(', ')})
            </label>
          )}
          <div className="flex gap-2">
            <button type="submit" disabled={!ready} className="bb-btn bb-btn-primary">Post</button>
            <button type="button" onClick={() => setWriting(false)} className="bb-btn">Cancel</button>
          </div>
        </form>
      ) : (
        <button
          type="button"
          disabled={!solved || posts.length >= MAX_SOLUTIONS}
          onClick={() => setWriting(true)}
          className="bb-btn bb-btn-primary"
        >
          <PenLine size={13} /> Post your solution
        </button>
      )}
      <p style={{ color: 'var(--muted)' }}>
        {!solved
          ? 'Solve the problem to post a solution.'
          : posts.length >= MAX_SOLUTIONS
          ? `You have ${MAX_SOLUTIONS} posts here. Delete one to add another.`
          : 'Posts are saved on this device and in your GitHub sync. Other people cannot see them yet.'}
      </p>

      {(posts.length > 0 || Object.keys(official).length > 0) && (
        <div className="bb-sections">
          {posts.map((post) => (
            <Post
              key={post.id}
              post={post}
              onDelete={() =>
                onChange({
                  solutions: posts.filter((p) => p.id !== post.id),
                  deletedSolutions: [...(progress?.deletedSolutions ?? []), post.id],
                })
              }
            />
          ))}
          {Object.keys(official).length > 0 && (
            <Section title="Official solution" badge={solved ? undefined : 'spoiler'}>
              <CodeFiles files={official} />
            </Section>
          )}
        </div>
      )}
    </div>
  );
};
