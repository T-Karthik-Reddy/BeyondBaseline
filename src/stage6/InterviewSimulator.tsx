import React, { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Clock, Pause, Play, RotateCcw } from 'lucide-react';
import type { ProblemProgress, ProblemSummary, Track } from '../types';

interface InterviewSimulatorProps {
  problems: ProblemSummary[];
  progressMap: Record<string, ProblemProgress>;
  onOpenProblem: (slug: string) => void;
}

export const InterviewSimulator: React.FC<InterviewSimulatorProps> = ({
  problems,
  progressMap,
  onOpenProblem,
}) => {
  const [focus, setFocus] = useState<'mixed' | Track>('mixed');
  const [mode, setMode] = useState<'closed-book' | 'hybrid' | 'ai-allowed'>('closed-book');
  const [minutes, setMinutes] = useState(30);
  const [count, setCount] = useState(3);
  const [roundSlugs, setRoundSlugs] = useState<string[]>([]);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!running || secondsLeft <= 0) return;
    const id = window.setTimeout(() => setSecondsLeft((t) => Math.max(0, t - 1)), 1000);
    return () => window.clearTimeout(id);
  }, [running, secondsLeft]);

  const startRound = () => {
    const pool = focus === 'mixed' ? [...problems] : problems.filter((p) => p.track === focus);
    // Deterministic-friendly shuffle using Math.random() for mock variety
    const shuffled = [...pool].sort(() => Math.random() - 0.5).slice(0, Math.min(count, pool.length));
    setRoundSlugs(shuffled.map((p) => p.slug));
    setSecondsLeft(minutes * 60);
    setRunning(true);
  };

  const fmtTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  const roundProblems = roundSlugs
    .map((slug) => problems.find((p) => p.slug === slug))
    .filter((p): p is ProblemSummary => Boolean(p));
  const solvedInRound = roundProblems.filter((p) => progressMap[p.slug]?.status === 'solved').length;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
          Honest scope: self-paced mock round builder drawing from your local {problems.length}-problem bank. No live interviewer or AI grading.
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium block">Track Focus</span>
            <select id="iv-focus" name="iv-focus" value={focus} onChange={(e) => setFocus(e.target.value as typeof focus)} className="w-full px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value="mixed">Mixed (All Tracks)</option>
              <option value="gym">Gym (From Scratch)</option>
              <option value="simulator">Flight Simulator (Debugging)</option>
              <option value="design">System Design</option>
              <option value="arena">Arena</option>
              <option value="compare">Model Comparison</option>
              <option value="paper">Research Papers</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-medium block">AI Policy</span>
            <select id="iv-mode" name="iv-mode" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)} className="w-full px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value="closed-book">Closed-Book (No AI)</option>
              <option value="hybrid">Hybrid (Hints OK)</option>
              <option value="ai-allowed">AI-Allowed</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-medium block">Duration (min)</span>
            <select id="iv-duration" name="iv-duration" value={minutes} onChange={(e) => setMinutes(Number(e.target.value))} className="w-full px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value={15}>15 minutes</option>
              <option value={30}>30 minutes</option>
              <option value={45}>45 minutes</option>
              <option value={60}>60 minutes</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="font-medium block">Questions</span>
            <select id="iv-count" name="iv-count" value={count} onChange={(e) => setCount(Number(e.target.value))} className="w-full px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value={2}>2 problems</option>
              <option value={3}>3 problems</option>
              <option value={4}>4 problems</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            onClick={startRound}
            className="text-xs font-semibold px-4 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            <Play size={13} /> {roundProblems.length ? 'Generate New Round' : 'Start Timed Round'}
          </button>
          {roundProblems.length > 0 && (
            <>
              <span className="text-xs font-mono font-bold px-3 py-1.5 rounded-lg flex items-center gap-1.5" style={{ background: 'var(--surface-2)' }}>
                <Clock size={13} /> {fmtTime(secondsLeft)}
              </span>
              <button
                type="button"
                onClick={() => setRunning((r) => !r)}
                className="text-xs px-3 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              >
                {running ? <Pause size={12} /> : <Play size={12} />} {running ? 'Pause' : 'Resume'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setRoundSlugs([]);
                  setRunning(false);
                }}
                className="text-xs px-2.5 py-1.5 rounded-lg border cursor-pointer"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                aria-label="Reset interview round"
              >
                <RotateCcw size={12} />
              </button>
            </>
          )}
        </div>
      </div>

      {roundProblems.length > 0 && (
        <div className="space-y-2.5">
          <div className="text-xs font-semibold">
            Round Checklist · {solvedInRound}/{roundProblems.length} solved · Policy: <span className="uppercase">{mode}</span>
          </div>
          {roundProblems.map((p, i) => {
            const solved = progressMap[p.slug]?.status === 'solved';
            return (
              <div key={p.slug} className="rounded-xl border p-4 flex flex-wrap items-center justify-between gap-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <div className="space-y-0.5 min-w-0">
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    {solved ? <CheckCircle2 size={15} style={{ color: 'var(--ok)' }} /> : <span className="font-mono text-xs opacity-60">#{i + 1}</span>}
                    <span>{p.title}</span>
                  </div>
                  <p className="text-xs" style={{ color: 'var(--muted)' }}>
                    {p.track} · {p.domain} · {p.difficulty} · ~{p.estimated_minutes} min
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onOpenProblem(p.slug)}
                  className="text-xs font-semibold px-3 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer"
                  style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                >
                  Open Problem <ArrowRight size={13} />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
