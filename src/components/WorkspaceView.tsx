import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Bookmark,
  BookOpen,
  CheckCircle2,
  ChartScatter,
  ChevronLeft,
  ChevronRight,
  ClipboardList,
  Clock,
  Cpu,
  Database,
  GitCompareArrows,
  Play,
  RotateCcw,
  Scale,
  ShieldAlert,
  Square,
  Terminal,
  Trophy,
  XCircle,
} from 'lucide-react';
import type {
  AppSettings,
  GradeResult,
  Problem,
  ProblemProgress,
} from '../types';
import { engine, type EnginePhase } from '../engine/engineClient';
import { CodeEditor } from './CodeEditor';
import { ParetoScatterChart, type ParetoPoint } from './Charts';
import { ComputeOffloadModal } from './ComputeOffloadModal';
import { ComparisonView } from './ComparisonView';
import { DataPreviewTab, hasDataset } from './DataPreviewTab';
import { ProblemPanel } from './ProblemPanel';
import type { SolutionPatch } from './Solutions';
import { Section, TrackChip } from './Ui';
import { DocsDrawer } from './DocsDrawer';

const SPLIT_STORAGE_KEY = 'bb-workspace-split';
const SPLIT_DEFAULT = 42;
const SPLIT_MIN = 26;
const SPLIT_MAX = 68;

function readInitialSplit(): number {
  try {
    const raw = localStorage.getItem(SPLIT_STORAGE_KEY);
    if (!raw) return SPLIT_DEFAULT;
    const n = Number(raw);
    if (!Number.isFinite(n)) return SPLIT_DEFAULT;
    return Math.min(SPLIT_MAX, Math.max(SPLIT_MIN, n));
  } catch {
    return SPLIT_DEFAULT;
  }
}

function formatTimer(totalSec: number): string {
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

interface WorkspaceViewProps {
  problem: Problem;
  files: Record<string, string>;
  progress?: ProblemProgress;
  settings: AppSettings;
  isDark: boolean;
  onBack: () => void;
  onPrevProblem?: () => void;
  onNextProblem?: () => void;
  hasPrev?: boolean;
  hasNext?: boolean;
  onFilesChange: (nextFiles: Record<string, string>) => void;
  onGraded: (result: GradeResult, diagnosisChecked: string[]) => void;
  onToggleBookmark: () => void;
  onSaveNotes: (notes: string) => void;
  onSaveSolutions: (patch: SolutionPatch) => void;
  onRevealHint?: (count: number) => void;
  onGiveUpEditorial?: () => void;
  onSaveDiagnosisChecklist: (checked: string[]) => void;
  onRateReview?: (days: number) => void;
  onOpenSyncSettings: () => void;
}

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  problem,
  files,
  progress,
  settings,
  isDark,
  onBack,
  onPrevProblem,
  onNextProblem,
  hasPrev = false,
  hasNext = false,
  onFilesChange,
  onGraded,
  onToggleBookmark,
  onSaveNotes,
  onSaveSolutions,
  onRevealHint,
  onGiveUpEditorial,
  onSaveDiagnosisChecklist,
  onRateReview,
  onOpenSyncSettings,
}) => {
  const fileList = useMemo(() => Object.keys(problem.workspace).sort(), [problem.workspace]);
  const [activeFile, setActiveFile] = useState<string>(
    fileList.includes(problem.entry_file) ? problem.entry_file : fileList[0]
  );
  const [diffMode, setDiffMode] = useState(false);
  const [wordWrap, setWordWrap] = useState(() => typeof window !== 'undefined' && window.innerWidth < 768);
  const [mobilePane, setMobilePane] = useState<'problem' | 'code'>('problem');
  const [outTab, setOutTab] = useState<'checks' | 'console' | 'tests' | 'audit'>('checks');
  const [customTestCode, setCustomTestCode] = useState<string>(
    `# Write your own assertions against ${problem.entry_file.replace(/\.py$/, '')}\nprint("Custom test harness ready.")\n`
  );
  const [customTestOut, setCustomTestOut] = useState<{ ok: boolean; stdout: string; stderr: string } | null>(null);
  const [telemetryPrompt, setTelemetryPrompt] = useState('');
  const [telemetryLog, setTelemetryLog] = useState<{ ts: string; note: string }[]>(() => {
    try {
      const raw = localStorage.getItem(`bb-telemetry-${problem.slug}`);
      if (!raw || raw.length > 100_000) return [];
      const parsed: unknown = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((e): e is { ts: string; note: string } =>
          Boolean(
            e &&
              typeof e === 'object' &&
              typeof (e as Record<string, unknown>).ts === 'string' &&
              typeof (e as Record<string, unknown>).note === 'string'
          )
        )
        .map((e) => ({ ts: e.ts.slice(0, 40), note: e.note.slice(0, 1000) }))
        .slice(0, 50);
    } catch {
      return [];
    }
  });
  const [diagChecked, setDiagChecked] = useState<string[]>(progress?.diagnosisChecked || []);
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState<EnginePhase>(() => (engine.isWarm() ? 'ready' : 'idle'));
  const [phaseText, setPhaseText] = useState(() =>
    engine.isWarm()
      ? 'Pyodide ready (cached in Worker A)'
      : 'Ready (Pyodide loads lazily on first run)'
  );
  const [result, setResult] = useState<GradeResult | null>(null);
  const [consoleOut, setConsoleOut] = useState<{ stdout: string; stderr: string; elapsedMs?: number; heapMb?: number; ok?: boolean }>({
    stdout: '',
    stderr: '',
  });
  const [offloadOpen, setOffloadOpen] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);
  const resultsRef = useRef<HTMLDivElement>(null);

  // Resizable split pane state
  const [splitPct, setSplitPct] = useState<number>(readInitialSplit);
  const splitContainerRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  // Optional clickable session timer
  const [timerRunning, setTimerRunning] = useState(false);
  const [timerSec, setTimerSec] = useState(0);

  useEffect(() => {
    if (!timerRunning) return;
    const id = window.setInterval(() => {
      setTimerSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [timerRunning]);

  useEffect(() => {
    try {
      localStorage.setItem(SPLIT_STORAGE_KEY, String(Math.round(splitPct * 10) / 10));
    } catch {
      // ignore storage quota errors
    }
  }, [splitPct]);

  useEffect(() => {
    const onPointerMove = (e: PointerEvent) => {
      if (!draggingRef.current) return;
      const container = splitContainerRef.current;
      if (!container) return;
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      setSplitPct(Math.min(SPLIT_MAX, Math.max(SPLIT_MIN, pct)));
    };
    const onPointerUp = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    return () => {
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const startSplitDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    draggingRef.current = true;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
  };

  const handleSplitKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setSplitPct((p) => Math.max(SPLIT_MIN, p - 2));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setSplitPct((p) => Math.min(SPLIT_MAX, p + 2));
    }
  };

  const modifiedCount = fileList.filter((f) => (files[f] ?? '') !== (problem.workspace[f] ?? '')).length;
  const activeLanguage = activeFile.endsWith('.json') ? 'JSON' : activeFile.endsWith('.sql') ? 'SQL' : 'Python';
  const currentHeapMb = result?.heapMb ?? consoleOut.heapMb;

  const handleRun = async () => {
    setBusy(true);
    setOutTab('console');
    const res = await engine.runCode(
      problem,
      files,
      activeFile.endsWith('.py') ? activeFile : problem.entry_file,
      settings.pyodideIndexUrl,
      settings.timeoutMultiplier,
      (p, d) => {
        setPhase(p);
        setPhaseText(d);
      }
    );
    setConsoleOut({ stdout: res.stdout, stderr: res.stderr, elapsedMs: res.elapsedMs, heapMb: res.heapMb, ok: res.ok });
    setBusy(false);
  };

  const handleRunCustomTests = async () => {
    setBusy(true);
    setOutTab('tests');
    const res = await engine.runCode(
      problem,
      { ...files, '__custom_tests__.py': customTestCode },
      '__custom_tests__.py',
      settings.pyodideIndexUrl,
      settings.timeoutMultiplier,
      (p, d) => {
        setPhase(p);
        setPhaseText(d);
      }
    );
    setCustomTestOut({ ok: res.ok, stdout: res.stdout, stderr: res.stderr });
    setBusy(false);
  };

  const workspaceHash = useMemo(() => {
    const joined = Object.entries(files).sort().map(([k, v]) => `${k}:${v}`).join('\n');
    let h = 2166136261;
    for (let i = 0; i < joined.length; i++) {
      h ^= joined.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(16).padStart(8, '0');
  }, [files]);

  const addTelemetryEntry = () => {
    const note = telemetryPrompt.trim();
    if (!note) return;
    const next = [{ ts: new Date().toISOString(), note }, ...telemetryLog].slice(0, 50);
    setTelemetryLog(next);
    setTelemetryPrompt('');
    try {
      localStorage.setItem(`bb-telemetry-${problem.slug}`, JSON.stringify(next));
    } catch {
      // ignore
    }
  };

  const exportAuditJson = () => {
    const payload = {
      problemSlug: problem.slug,
      track: problem.track,
      seed: problem.seed,
      aiPolicy: problem.ai_policy,
      packages: problem.packages,
      workspaceHash,
      lastResult: result ? { passed: result.passed, score: result.score, elapsedMs: result.elapsedMs, source: result.source } : null,
      telemetryLog,
      exportedAt: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `audit-${problem.slug}-${workspaceHash}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSubmit = async () => {
    setBusy(true);
    setOutTab('checks');
    const res = await engine.submitAndGrade(
      problem,
      files,
      settings.pyodideIndexUrl,
      settings.timeoutMultiplier,
      diagChecked,
      (p, d) => {
        setPhase(p);
        setPhaseText(d);
      }
    );
    setResult(res);
    setConsoleOut({ stdout: res.stdout || '', stderr: res.stderr || '', elapsedMs: res.elapsedMs, heapMb: res.heapMb, ok: res.passed });
    // Cancelled runs (user pressed Stop) must NEVER record an attempt or failure.
    if (!res.cancelled) {
      onGraded(res, diagChecked);
      window.setTimeout(() => resultsRef.current?.focus(), 20);
    }
    setBusy(false);
  };

  const handleStop = () => {
    engine.cancelRun();
    setBusy(false);
    setPhase('error');
    setPhaseText('Stopped — Worker A terminated cleanly.');
  };

  const handleReset = () => {
    if (confirm('Reset all workspace files back to the original starter code?')) {
      onFilesChange({ ...problem.workspace });
    }
  };

  const toggleDiag = (id: string) => {
    const next = diagChecked.includes(id)
      ? diagChecked.filter((x) => x !== id)
      : [...diagChecked, id];
    setDiagChecked(next);
    onSaveDiagnosisChecklist(next);
  };

  const pareto = problem.pareto_config;
  const paretoPoints = useMemo<ParetoPoint[]>(() => {
    if (!pareto) return [];
    const pts: ParetoPoint[] = pareto.references.map(({ id, label, x, y, tier }) => ({ id, label, x, y, tier }));
    const m = result?.metrics || progress?.bestMetrics;
    const x = m?.[pareto.xKey];
    const y = m?.[pareto.yKey];
    if (typeof x === 'number' && typeof y === 'number') {
      pts.push({
        id: 'you',
        label: result ? 'This run' : 'Your best',
        x,
        y,
        tier: m?.tier === 'gold' ? 'gold' : m?.tier === 'pass' ? 'pass' : 'baseline',
        isUser: true,
      });
    }
    return pts;
  }, [pareto, result, progress]);
  const paretoMetrics = pareto
    ? [...new Set([pareto.yKey, pareto.xKey, 'latency_ratio', 'pareto_score'])]
    : [];

  const policyLabel =
    problem.ai_policy === 'closed-book'
      ? 'Closed-Book'
      : problem.ai_policy === 'hybrid'
      ? 'Hybrid'
      : 'AI-Allowed';

  const hasNavChevrons = Boolean(onPrevProblem || onNextProblem);

  return (
    <div className="flex flex-col min-h-[calc(100dvh-56px)] lg:h-[calc(100dvh-56px)]">
      {/* Flat Research Instrument Top Toolbar */}
      <header
        className="min-h-12 h-auto lg:h-12 flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 lg:py-0 border-b shrink-0"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={onBack}
            className="bb-btn text-xs min-h-[30px] px-2.5 shrink-0"
          >
            <ArrowLeft size={13} />
            <span className="hidden sm:inline">Problem List</span>
            <span className="sm:hidden">Back</span>
          </button>

          {hasNavChevrons && (
            <div
              className="hidden sm:inline-flex items-center border rounded-[4px] overflow-hidden shrink-0"
              style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
            >
              <button
                type="button"
                onClick={onPrevProblem}
                disabled={!hasPrev}
                aria-label="Previous problem"
                title="Previous problem"
                className="w-7 h-[28px] flex items-center justify-center border-r cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                style={{ borderColor: 'var(--border)', color: 'var(--text-2)' }}
              >
                <ChevronLeft size={14} />
              </button>
              <button
                type="button"
                onClick={onNextProblem}
                disabled={!hasNext}
                aria-label="Next problem"
                title="Next problem"
                className="w-7 h-[28px] flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                style={{ color: 'var(--text-2)' }}
              >
                <ChevronRight size={14} />
              </button>
            </div>
          )}

          <span className="hidden sm:inline text-xs select-none" style={{ color: 'var(--border-strong)' }}>/</span>

          <div className="flex items-center gap-2 min-w-0 flex-wrap">
            <h1 className="text-[14px] font-semibold leading-tight truncate">{problem.title}</h1>
            <TrackChip track={problem.track} />
            <span
              className="text-xs px-1.5 py-0.5 rounded-[4px] border whitespace-nowrap"
              style={{ borderColor: 'var(--border)', background: 'var(--surface-2)', color: 'var(--text-2)' }}
            >
              {policyLabel}
            </span>
            {progress?.status === 'solved' && (
              <span
                className="text-xs font-medium px-1.5 py-0.5 rounded-[4px] border flex items-center gap-1 whitespace-nowrap"
                style={{ background: 'var(--ok-bg)', borderColor: 'var(--ok)', color: 'var(--ok)' }}
              >
                <CheckCircle2 size={12} /> Solved
              </span>
            )}
            {progress?.assisted && (
              <span
                className="text-xs font-medium px-1.5 py-0.5 rounded-[4px] border whitespace-nowrap"
                style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)', color: 'var(--warn)' }}
              >
                Assisted
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setTimerRunning((r) => !r)}
            onDoubleClick={() => {
              setTimerRunning(false);
              setTimerSec(0);
            }}
            className="bb-btn font-mono text-xs min-h-[30px] px-2.5 tabular-nums"
            style={{
              borderColor: timerRunning ? 'var(--accent)' : 'var(--border)',
              color: timerRunning ? 'var(--text)' : 'var(--text-2)',
              background: timerRunning ? 'var(--accent-soft)' : 'var(--surface)',
            }}
            title={timerRunning ? 'Click to pause timer · Double-click to reset' : 'Click to start session timer · Double-click to reset'}
            aria-label={`Session timer ${formatTimer(timerSec)}${timerRunning ? ' running' : ' paused'}`}
          >
            <Clock size={12} style={{ color: timerRunning ? 'var(--accent)' : 'var(--muted)' }} />
            {formatTimer(timerSec)}
          </button>

          <button
            type="button"
            onClick={() => setDocsOpen(true)}
            className="bb-btn text-xs min-h-[30px] px-2.5"
            title="Open offline API quick reference"
          >
            <BookOpen size={13} style={{ color: 'var(--text-2)' }} /> Docs
          </button>

          {problem.ai_policy !== 'closed-book' && (
            <button
              type="button"
              onClick={() => setOffloadOpen(true)}
              className="bb-btn text-xs min-h-[30px] px-2.5"
              title="Export to Google Colab or Kaggle for free GPU/CPU compute"
            >
              <Cpu size={13} style={{ color: 'var(--text-2)' }} />
              <span className="hidden md:inline">Colab / Kaggle</span>
            </button>
          )}

          <button
            type="button"
            onClick={onToggleBookmark}
            className="bb-btn min-h-[30px] w-[30px] p-0"
            style={{
              background: progress?.bookmarked ? 'var(--accent-soft)' : 'var(--surface)',
              borderColor: progress?.bookmarked ? 'var(--accent)' : 'var(--border)',
              color: progress?.bookmarked ? 'var(--accent)' : 'var(--muted)',
            }}
            aria-label="Toggle bookmark"
            aria-pressed={Boolean(progress?.bookmarked)}
          >
            <Bookmark size={14} fill={progress?.bookmarked ? 'currentColor' : 'none'} />
          </button>
        </div>
      </header>

      {/* Mobile Sticky Tab Toggle */}
      <div
        role="tablist"
        aria-label="Workspace pane toggle"
        className="lg:hidden sticky top-0 z-10 flex border-b shrink-0"
        style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
      >
        <button
          type="button"
          role="tab"
          aria-selected={mobilePane === 'problem'}
          onClick={() => setMobilePane('problem')}
          className="bb-tab flex-1 py-2.5 text-center cursor-pointer"
        >
          Problem
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mobilePane === 'code'}
          onClick={() => setMobilePane('code')}
          className="bb-tab flex-1 py-2.5 text-center cursor-pointer"
        >
          Code
        </button>
      </div>

      {/* Main Resizable Split Workspace */}
      <div
        ref={splitContainerRef}
        className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-hidden"
      >
        {/* Left Info Pane */}
        <aside
          className={`${mobilePane === 'problem' ? 'flex' : 'hidden'} lg:flex flex-col min-h-0 lg:w-[var(--bb-split)] lg:shrink-0 border-b lg:border-b-0`}
          style={
            {
              '--bb-split': `${splitPct}%`,
              background: 'var(--surface)',
              borderColor: 'var(--border)',
            } as React.CSSProperties
          }
        >
          <div className="p-4 flex-1 overflow-y-auto space-y-3">
            {/* Constraint Shift Alert */}
            {problem.constraint_shift && (result?.constraint_shift_triggered || progress?.status === 'solved') && (
              <div
                className="p-3 rounded-[6px] border text-xs space-y-1"
                style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)', color: 'var(--warn)' }}
              >
                <div className="font-semibold flex items-center gap-1.5">
                  <AlertTriangle size={14} /> {problem.constraint_shift.title}
                </div>
                <p style={{ color: 'var(--text)' }}>{problem.constraint_shift.description}</p>
              </div>
            )}

            <ProblemPanel
              problem={problem}
              files={files}
              progress={progress}
              onSaveNotes={onSaveNotes}
              onSaveSolutions={onSaveSolutions}
              onRevealHint={onRevealHint}
              onGiveUpEditorial={onGiveUpEditorial}
              sections={
                <>
                  {(problem.track === 'compare' || problem.track === 'paper') && (
                    <Section title={problem.track === 'paper' ? 'Your results' : 'Your comparison'} icon={<Scale size={15} />} openWhen={Boolean(result?.comparison)}>
                      {result?.comparison ? (
                        <ComparisonView table={result.comparison} />
                      ) : (
                        <p className="text-xs" style={{ color: 'var(--muted)' }}>
                          {problem.track === 'paper' ? 'Submit your code to see what your experiment found.' : 'Submit your code to see the models side by side.'}
                        </p>
                      )}
                    </Section>
                  )}
                  {problem.diagnosis_items && (
                    <Section
                      title="Diagnosis checklist"
                      icon={<ClipboardList size={15} />}
                      badge={`${diagChecked.length}/${problem.diagnosis_items.length}`}
                    >
                      <div className="space-y-3">
                        <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                          Check every root cause you found before submitting. Your primary Diagnosis Score is measured automatically by how many single-bug mutants your <code>{problem.diagnosis_file}</code> kills!
                        </p>
                        {problem.diagnosis_items.map((item) => {
                          const checked = diagChecked.includes(item.id);
                          return (
                            <label
                              key={item.id}
                              className="flex items-start gap-2.5 p-3 rounded-[6px] border text-xs cursor-pointer"
                              style={{
                                background: checked ? 'var(--accent-soft)' : 'var(--surface-2)',
                                borderColor: checked ? 'var(--accent)' : 'var(--border)',
                              }}
                            >
                              <input type="checkbox" checked={checked} onChange={() => toggleDiag(item.id)} className="mt-0.5" />
                              <div>
                                <div className="font-medium">{item.label}</div>
                                {progress?.status === 'solved' && (
                                  <div className="font-mono text-xs mt-0.5" style={{ color: 'var(--muted)' }}>
                                    {item.distractor ? 'Distractor (not a real bug)' : `Root-cause file: ${item.file}`}
                                  </div>
                                )}
                              </div>
                            </label>
                          );
                        })}
                      </div>
                    </Section>
                  )}
                  {pareto && (
                    <Section title="Pareto chart" icon={<ChartScatter size={15} />}>
                      <div className="space-y-3">
                        <p className="text-xs" style={{ color: 'var(--muted)' }}>
                          Trade off {pareto?.yLabel} against {pareto?.xLabel}. Aim for the dashed <strong>Gold Zone</strong> (top-left).
                        </p>
                        <div className="p-2 rounded-[6px] border" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                          {pareto && <ParetoScatterChart points={paretoPoints} config={pareto} />}
                        </div>
                        {progress?.bestMetrics && (
                          <div className="grid grid-cols-2 gap-2 text-xs">
                            {paretoMetrics.map((k) => (
                              <div key={k} className="p-2.5 rounded-[4px] border" style={{ borderColor: 'var(--border)' }}>
                                <div className="text-xs uppercase" style={{ color: 'var(--muted)' }}>{k.replace(/_/g, ' ')}</div>
                                <div className="font-mono font-semibold text-sm">{String(progress.bestMetrics?.[k] ?? '—')}</div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </Section>
                  )}
                  {hasDataset(problem) && (
                    <Section title="Data preview" icon={<Database size={15} />}>
                      <DataPreviewTab problem={problem} files={files} pyodideIndexUrl={settings.pyodideIndexUrl} />
                    </Section>
                  )}
                </>
              }
            />
          </div>
        </aside>

        {/* Resizable Vertical Drag Handle (Desktop) */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize problem and editor panes"
          aria-valuemin={SPLIT_MIN}
          aria-valuemax={SPLIT_MAX}
          aria-valuenow={Math.round(splitPct)}
          tabIndex={0}
          onPointerDown={startSplitDrag}
          onKeyDown={handleSplitKeyDown}
          className="hidden lg:flex w-[6px] shrink-0 cursor-col-resize items-center justify-center border-x select-none transition-colors hover:bg-[var(--surface-hover)] focus-visible:outline-none focus-visible:ring-1"
          style={{
            background: 'var(--bg)',
            borderColor: 'var(--border)',
          }}
          title="Drag to resize panes"
        >
          <span className="w-[2px] h-8 rounded-[1px]" style={{ background: 'var(--border-strong)' }} />
        </div>

        {/* Right: Multi-File Editor + Action Bar + Output Drawer */}
        <section
          className={`${mobilePane === 'code' ? 'flex' : 'hidden'} lg:flex flex-1 flex-col min-w-0 min-h-0 overflow-hidden`}
        >
          {/* File Tabs */}
          <div
            className="flex items-center justify-between gap-2 px-2 border-b shrink-0 overflow-x-auto"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <div className="flex items-center">
              {fileList.map((filename) => {
                const isActive = filename === activeFile;
                const isModified = (files[filename] ?? '') !== (problem.workspace[filename] ?? '');
                return (
                  <button
                    key={filename}
                    type="button"
                    onClick={() => setActiveFile(filename)}
                    className="text-xs font-mono px-3 py-2 border-r flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
                    style={{
                      background: isActive ? 'var(--surface)' : 'transparent',
                      borderColor: 'var(--border)',
                      color: isActive ? 'var(--text)' : 'var(--muted)',
                      fontWeight: isActive ? 600 : 400,
                    }}
                  >
                    {filename}
                    {isModified && <span className="w-1.5 h-1.5 rounded-[2px]" style={{ background: 'var(--accent)' }} title="Modified" />}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1.5 shrink-0 pr-1 text-xs" style={{ color: 'var(--muted)' }}>
              <span className="font-mono">{activeLanguage}</span>
            </div>
          </div>

          {/* Optional Diff Mode Caption Bar */}
          {diffMode && (
            <div
              className="grid grid-cols-2 px-3 py-1.5 text-xs font-mono border-b shrink-0"
              style={{ background: 'var(--accent-soft)', borderColor: 'var(--border)', color: 'var(--accent)' }}
            >
              <span>Original (Starter): {activeFile}</span>
              <span className="pl-3 border-l" style={{ borderColor: 'var(--border)' }}>Modified (Your Workspace): {activeFile}</span>
            </div>
          )}

          {/* Monaco Editor */}
          <div className="flex-1 min-h-[260px] overflow-hidden" style={{ background: 'var(--surface)' }}>
            <CodeEditor
              path={`${problem.slug}/${activeFile}`}
              value={files[activeFile] ?? ''}
              originalValue={problem.workspace[activeFile] ?? ''}
              diffMode={diffMode}
              wordWrap={wordWrap}
              isDark={isDark}
              language={activeFile.endsWith('.json') ? 'json' : activeFile.endsWith('.sql') ? 'sql' : 'python'}
              onChange={(nextVal) => onFilesChange({ ...files, [activeFile]: nextVal })}
            />
          </div>

          {/* Bottom-Right Action Bar (right above output drawer) */}
          <div
            className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 border-t shrink-0"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <div className="flex items-center gap-2 text-xs" style={{ color: 'var(--muted)' }}>
              <span className="font-mono">Spaces: 4</span>
              <span style={{ color: 'var(--border-strong)' }}>·</span>
              <span className="font-mono hidden sm:inline">{activeLanguage}</span>
              <span className="hidden sm:inline" style={{ color: 'var(--border-strong)' }}>·</span>
              <button
                type="button"
                aria-pressed={wordWrap}
                onClick={() => setWordWrap((w) => !w)}
                className="text-xs font-medium px-2 py-0.5 rounded-[4px] border cursor-pointer"
                style={{
                  background: wordWrap ? 'var(--accent-soft)' : 'transparent',
                  borderColor: wordWrap ? 'var(--accent)' : 'transparent',
                  color: wordWrap ? 'var(--accent)' : 'var(--muted)',
                }}
                title="Toggle line wrapping"
              >
                Wrap
              </button>
              <button
                type="button"
                aria-pressed={diffMode}
                onClick={() => setDiffMode((d) => !d)}
                className="text-xs font-medium px-2 py-0.5 rounded-[4px] border flex items-center gap-1 cursor-pointer"
                style={{
                  background: diffMode ? 'var(--accent-soft)' : 'transparent',
                  borderColor: diffMode ? 'var(--accent)' : 'transparent',
                  color: diffMode ? 'var(--accent)' : 'var(--muted)',
                }}
                title="Compare your changes against starter code"
              >
                <GitCompareArrows size={12} /> Diff{modifiedCount > 0 ? ` (${modifiedCount})` : ''}
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="text-xs font-medium px-2 py-0.5 rounded-[4px] flex items-center gap-1 cursor-pointer"
                style={{ color: 'var(--muted)' }}
                title="Reset all files to starter code"
              >
                <RotateCcw size={12} /> Reset
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              {busy ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="bb-btn text-xs min-h-[30px] px-3 font-semibold"
                  style={{ background: 'var(--danger)', borderColor: 'var(--danger)', color: '#FFFFFF' }}
                >
                  <Square size={12} fill="currentColor" /> Stop
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={handleRun}
                    className="bb-btn text-xs min-h-[30px] px-3"
                  >
                    <Play size={12} /> Run
                  </button>
                  <button
                    type="button"
                    onClick={handleSubmit}
                    className="bb-btn bb-btn-primary text-xs min-h-[30px] px-3.5"
                  >
                    <Trophy size={12} /> Submit &amp; Grade
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Bottom Output & Grading Drawer */}
          <div
            className="h-[245px] shrink-0 border-t flex flex-col"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <div
              className="flex items-center justify-between gap-2 px-3 border-b shrink-0 overflow-x-auto"
              style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
            >
              <div className="flex items-center" role="tablist" aria-label="Output drawer tabs">
                <button
                  type="button"
                  role="tab"
                  aria-selected={outTab === 'checks'}
                  onClick={() => setOutTab('checks')}
                  className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer"
                >
                  Grading Results
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={outTab === 'console'}
                  onClick={() => setOutTab('console')}
                  className="bb-tab text-xs font-medium px-2.5 py-2 flex items-center gap-1 cursor-pointer"
                >
                  <Terminal size={12} /> Console
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={outTab === 'tests'}
                  onClick={() => setOutTab('tests')}
                  className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer"
                >
                  Custom Tests
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={outTab === 'audit'}
                  onClick={() => setOutTab('audit')}
                  className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer"
                >
                  Audit &amp; Telemetry
                </button>
              </div>
              <div className="flex items-center gap-2 text-xs font-mono shrink-0" style={{ color: 'var(--muted)' }}>
                {result?.relativeSpeed !== undefined ? (
                  <span className="px-1.5 py-0.5 rounded-[4px] border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)', color: 'var(--text)' }}>
                    {result.relativeSpeed}x ref ({result.elapsedMs} ms)
                  </span>
                ) : !result && consoleOut.elapsedMs === undefined ? (
                  <span>Not run yet</span>
                ) : null}
              </div>
            </div>

            <div
              ref={resultsRef}
              tabIndex={-1}
              className="flex-1 overflow-y-auto p-3 text-xs space-y-2.5 focus:outline-none focus-visible:ring-2"
            >
              {outTab === 'checks' ? (
                result ? (
                  <>
                    <div
                      className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-[6px] border"
                      style={{
                        background: result.passed ? 'var(--ok-bg)' : 'var(--danger-bg)',
                        borderColor: result.passed ? 'var(--ok)' : 'var(--danger)',
                        color: result.passed ? 'var(--ok)' : 'var(--danger)',
                      }}
                    >
                      <span className="font-semibold flex items-center gap-1.5">
                        {result.passed ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
                        {result.summary}
                      </span>
                      <span className="font-mono font-semibold">
                        Score: {result.score}/100 {result.source === 'colab-kaggle' ? '· Remote Receipt' : '· Worker B'}
                      </span>
                    </div>

                    {result.passed && onRateReview && (
                      <div className="flex flex-wrap items-center gap-1.5 px-2.5 py-2 rounded-[6px] border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                        <span className="text-xs font-medium mr-1" style={{ color: 'var(--muted)' }}>Schedule SM-2 Review:</span>
                        {([
                          ['Again (1d)', 1],
                          ['Hard (2d)', 2],
                          ['Good (4d)', 4],
                          ['Easy (7d)', 7],
                        ] as const).map(([label, days]) => (
                          <button
                            key={label}
                            type="button"
                            onClick={() => onRateReview(days)}
                            className="text-xs font-medium px-2 py-0.5 rounded-[4px] border cursor-pointer"
                            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    )}

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-1.5">
                      {result.checks.map((chk) => (
                        <div
                          key={chk.id}
                          className="flex items-start gap-2 px-2.5 py-2 rounded-[4px] border"
                          style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}
                        >
                          {chk.passed ? (
                            <CheckCircle2 size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--ok)' }} />
                          ) : (
                            <XCircle size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--danger)' }} />
                          )}
                          <div className="min-w-0">
                            <div className="font-medium leading-tight">{chk.name}</div>
                            <div className="font-mono text-xs truncate" style={{ color: 'var(--muted)' }}>
                              {chk.message}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>

                    {result.diagnosis && (
                      <div className="pt-2 border-t space-y-2" style={{ borderColor: 'var(--border)' }}>
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <span className="font-semibold flex items-center gap-1.5">
                            <ShieldAlert size={13} style={{ color: 'var(--accent)' }} />
                            Diagnosis Score (Mutant Kill Rate): {result.diagnosis.killedCount}/{result.diagnosis.totalMutants} ({result.diagnosis.killRate}%)
                          </span>
                          {!result.diagnosis.refPassed && (
                            <span className="text-xs font-medium" style={{ color: 'var(--danger)' }}>
                              Failed on clean ref: {result.diagnosis.refError}
                            </span>
                          )}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
                          {result.diagnosis.mutants.map((m) => (
                            <div
                              key={m.id}
                              className="px-2.5 py-1.5 rounded-[4px] border text-xs"
                              style={{
                                borderColor: m.killed ? 'var(--ok)' : 'var(--warn)',
                                background: m.killed ? 'var(--ok-bg)' : 'var(--warn-bg)',
                              }}
                            >
                              <div className="font-mono font-semibold">{m.id}: {m.killed ? 'KILLED' : 'SURVIVED'}</div>
                              <div className="truncate opacity-85">{m.detail}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="space-y-1.5" style={{ color: 'var(--muted)' }}>
                    <p>
                      Click <strong>Submit &amp; Grade</strong> to run your code in <strong>Worker A</strong> and verify outputs inside isolated <strong>Worker B</strong>
                      {problem.ai_policy !== 'closed-book' && (
                        <> — or click <strong>Colab / Kaggle</strong> to run on your own free GPU/CPU and import the receipt back.</>
                      )}
                      {problem.ai_policy === 'closed-book' && '.'}
                    </p>
                    <p className="text-xs">
                      Grades run locally in your browser (honour-system, no server-side hidden tests).
                    </p>
                  </div>
                )
              ) : outTab === 'tests' ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs" style={{ color: 'var(--muted)' }}>
                      Run custom Python assertions against your workspace inside sandboxed Worker A.
                    </span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleRunCustomTests}
                      className="bb-btn bb-btn-primary text-xs min-h-[28px] px-2.5"
                    >
                      Run Custom Tests
                    </button>
                  </div>
                  <textarea
                    rows={4}
                    spellCheck={false}
                    aria-label="Custom user test code"
                    value={customTestCode}
                    onChange={(e) => setCustomTestCode(e.target.value)}
                    className="w-full p-2 rounded-[4px] border text-xs font-mono"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  {customTestOut && (
                    <div
                      className="p-2 rounded-[4px] border font-mono text-xs whitespace-pre-wrap"
                      style={{
                        background: customTestOut.ok ? 'var(--ok-bg)' : 'var(--danger-bg)',
                        borderColor: customTestOut.ok ? 'var(--ok)' : 'var(--danger)',
                        color: customTestOut.ok ? 'var(--ok)' : 'var(--danger)',
                      }}
                    >
                      {customTestOut.stdout && <div style={{ color: 'var(--text)' }}>{customTestOut.stdout}</div>}
                      {customTestOut.stderr && <div>{customTestOut.stderr}</div>}
                    </div>
                  )}
                </div>
              ) : outTab === 'audit' ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                  <div className="space-y-1.5 p-2.5 rounded-[6px] border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                    <div className="flex items-center justify-between">
                      <span className="font-semibold">Reproducibility Audit</span>
                      <button type="button" onClick={exportAuditJson} className="bb-btn text-xs min-h-[26px] px-2">
                        Export JSON
                      </button>
                    </div>
                    <div className="font-mono space-y-0.5" style={{ color: 'var(--muted)' }}>
                      <div>Slug: {problem.slug} · Seed: {problem.seed}</div>
                      <div>Workspace Hash: <strong>{workspaceHash}</strong></div>
                      <div>Packages: {problem.packages.join(', ') || 'stdlib'}</div>
                      <div>Modified Files: {modifiedCount} · Policy: {policyLabel}</div>
                    </div>
                  </div>
                  <div className="space-y-1.5 p-2.5 rounded-[6px] border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                    <div className="font-semibold">AI Session Telemetry Log ({telemetryLog.length})</div>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={telemetryPrompt}
                        onChange={(e) => setTelemetryPrompt(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && addTelemetryEntry()}
                        placeholder="Log prompt / edit hypothesis..."
                        className="flex-1 px-2 py-1 rounded-[4px] border text-xs"
                        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                      />
                      <button type="button" onClick={addTelemetryEntry} className="bb-btn bb-btn-primary text-xs min-h-[28px] px-2.5">
                        Log
                      </button>
                    </div>
                    {telemetryLog.slice(0, 3).map((entry) => (
                      <div key={entry.ts} className="font-mono text-xs truncate" style={{ color: 'var(--muted)' }}>
                        {entry.note}
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="font-mono text-xs space-y-2 whitespace-pre-wrap">
                  {consoleOut.elapsedMs !== undefined && (
                    <div style={{ color: consoleOut.ok ? 'var(--ok)' : 'var(--danger)' }}>
                      Exit {consoleOut.ok ? 'OK' : 'ERR'} · {consoleOut.elapsedMs.toFixed(1)} ms
                      {consoleOut.heapMb !== undefined ? ` · ${consoleOut.heapMb} MB WASM heap` : ''}
                    </div>
                  )}
                  {consoleOut.stdout && <div>{consoleOut.stdout}</div>}
                  {consoleOut.stderr && <div style={{ color: 'var(--danger)' }}>{consoleOut.stderr}</div>}
                  {!consoleOut.stdout && !consoleOut.stderr && (
                    <div style={{ color: 'var(--muted)' }}>
                      {consoleOut.elapsedMs !== undefined
                        ? '(Program finished with no output printed.)'
                        : `No output yet. Click Run to execute ${activeFile} in the browser sandbox.`}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Full-Width Bottom Status Bar */}
      <footer
        className="h-7 border-t px-3 flex items-center justify-between gap-3 shrink-0 font-mono text-xs overflow-hidden"
        style={{ background: 'var(--bg)', borderColor: 'var(--border)', color: 'var(--muted)' }}
      >
        <div className="flex items-center gap-2 min-w-0 truncate">
          <span className="hidden sm:inline shrink-0">Saved locally</span>
          <span className="hidden sm:inline shrink-0" style={{ color: 'var(--border-strong)' }}>·</span>
          <span className="shrink-0">Seed: {problem.seed}</span>
          <span className="shrink-0" style={{ color: 'var(--border-strong)' }}>·</span>
          <span className="truncate flex items-center gap-1.5" role="status" aria-live="polite">
            <span
              className="w-2 h-2 rounded-[2px] shrink-0"
              style={{
                background:
                  phase === 'error'
                    ? 'var(--danger)'
                    : phase === 'ready'
                    ? 'var(--ok)'
                    : phase === 'idle'
                    ? 'var(--muted)'
                    : 'var(--accent)',
              }}
            />
            {phaseText}
          </span>
          {currentHeapMb !== undefined && (
            <>
              <span className="hidden md:inline shrink-0" style={{ color: 'var(--border-strong)' }}>·</span>
              <span className="hidden md:inline shrink-0" title="Pyodide WASM linear memory (proxy for RAM)">
                {currentHeapMb} MB heap
              </span>
            </>
          )}
        </div>
        <div className="shrink-0 hidden sm:block">Client-side grading (honour-system)</div>
      </footer>

      <DocsDrawer open={docsOpen} onClose={() => setDocsOpen(false)} />
      <ComputeOffloadModal
        open={offloadOpen}
        problem={problem}
        files={files}
        githubConfig={settings.github}
        onClose={() => setOffloadOpen(false)}
        onReceiptImported={(r, label) => {
          setResult(r);
          setPhase('ready');
          setPhaseText(`Imported verified receipt from ${label}`);
          onGraded(r, diagChecked);
        }}
        onOpenSyncSettings={() => {
          setOffloadOpen(false);
          onOpenSyncSettings();
        }}
      />
    </div>
  );
};
