import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Bookmark,
  BookOpen,
  CheckCircle2,
  Cpu,
  GitCompareArrows,
  Play,
  RotateCcw,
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
import { renderSafeMarkdown } from '../services/markdown';
import { CodeEditor } from './CodeEditor';
import { ParetoScatterChart, type ParetoPoint } from './Charts';
import { ComputeOffloadModal } from './ComputeOffloadModal';
import { DataPreviewTab } from './DataPreviewTab';
import { ConceptVisualizer } from './ConceptVisualizer';
import { DocsDrawer } from './DocsDrawer';

interface WorkspaceViewProps {
  problem: Problem;
  files: Record<string, string>;
  progress?: ProblemProgress;
  settings: AppSettings;
  isDark: boolean;
  onBack: () => void;
  onFilesChange: (nextFiles: Record<string, string>) => void;
  onGraded: (result: GradeResult, diagnosisChecked: string[]) => void;
  onToggleBookmark: () => void;
  onSaveNotes: (notes: string) => void;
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
  onFilesChange,
  onGraded,
  onToggleBookmark,
  onSaveNotes,
  onSaveDiagnosisChecklist,
  onRateReview,
  onOpenSyncSettings,
}) => {
  const fileList = useMemo(() => Object.keys(problem.workspace).sort(), [problem.workspace]);
  const [activeFile, setActiveFile] = useState<string>(
    fileList.includes(problem.entry_file) ? problem.entry_file : fileList[0]
  );
  const [diffMode, setDiffMode] = useState(false);
  const [leftTab, setLeftTab] = useState<'statement' | 'data' | 'hints' | 'editorial' | 'diagnosis' | 'pareto' | 'notes'>('statement');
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
  const [hintsShown, setHintsShown] = useState(progress?.hintsRevealed || 0);
  const [editorialRevealed, setEditorialRevealed] = useState(progress?.status === 'solved');
  const [diagChecked, setDiagChecked] = useState<string[]>(progress?.diagnosisChecked || []);
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState<EnginePhase>(() => (engine.isWarm() ? 'ready' : 'idle'));
  const [phaseText, setPhaseText] = useState(() =>
    engine.isWarm()
      ? 'Pyodide ready (cached in Worker A)'
      : 'Ready (Pyodide loads lazily on first run)'
  );
  const [result, setResult] = useState<GradeResult | null>(null);
  const [consoleOut, setConsoleOut] = useState<{ stdout: string; stderr: string; elapsedMs?: number; ok?: boolean }>({
    stdout: '',
    stderr: '',
  });
  const [offloadOpen, setOffloadOpen] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);

  const statementHtml = useMemo(() => renderSafeMarkdown(problem.statement), [problem.statement]);
  const editorialHtml = useMemo(() => renderSafeMarkdown(problem.editorial), [problem.editorial]);
  const hintSections = useMemo(() => {
    return problem.hints
      .split(/(?=^##\s+)/m)
      .map((s) => s.trim())
      .filter(Boolean);
  }, [problem.hints]);

  const modifiedCount = fileList.filter((f) => (files[f] ?? '') !== (problem.workspace[f] ?? '')).length;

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
    setConsoleOut({ stdout: res.stdout, stderr: res.stderr, elapsedMs: res.elapsedMs, ok: res.ok });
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
    setConsoleOut({ stdout: res.stdout || '', stderr: res.stderr || '', elapsedMs: res.elapsedMs, ok: res.passed });
    onGraded(res, diagChecked);
    if (res.passed) setEditorialRevealed(true);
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
      ? 'Closed-Book (No AI)'
      : problem.ai_policy === 'hybrid'
      ? 'Hybrid (Hints OK)'
      : 'AI-Allowed';

  return (
    <div className="flex flex-col h-[calc(100vh-56px)] min-h-[620px]">
      {/* Top Problem Toolbar */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b shrink-0"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={onBack}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer shrink-0"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            <ArrowLeft size={13} /> Back
          </button>
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h1 className="text-sm font-bold truncate">{problem.title}</h1>
              <span
                className="text-[10px] font-semibold uppercase px-1.5 py-0.5 rounded"
                style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}
              >
                {problem.track}
              </span>
              <span className="text-[10px] px-1.5 py-0.5 rounded border" style={{ borderColor: 'var(--border)', color: 'var(--muted)' }}>
                {policyLabel}
              </span>
              {progress?.status === 'solved' && (
                <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded flex items-center gap-1" style={{ background: 'var(--ok-bg)', color: 'var(--ok)' }}>
                  <CheckCircle2 size={11} /> Solved
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setDocsOpen(true)}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            title="Open offline API quick reference"
          >
            <BookOpen size={13} style={{ color: 'var(--accent)' }} /> Docs
          </button>
          <button
            type="button"
            onClick={() => setOffloadOpen(true)}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            title="Export to Google Colab or Kaggle for free GPU/CPU compute"
          >
            <Cpu size={13} style={{ color: 'var(--accent)' }} /> Colab / Kaggle
          </button>
          <button
            type="button"
            onClick={onToggleBookmark}
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{
              background: progress?.bookmarked ? 'var(--accent-soft)' : 'var(--surface)',
              borderColor: progress?.bookmarked ? 'var(--accent)' : 'var(--border)',
              color: progress?.bookmarked ? 'var(--accent)' : 'var(--muted)',
            }}
            aria-label="Toggle bookmark"
          >
            <Bookmark size={14} fill={progress?.bookmarked ? 'currentColor' : 'none'} />
          </button>
          {busy ? (
            <button
              type="button"
              onClick={handleStop}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--danger)', color: '#fff' }}
            >
              <Square size={12} fill="currentColor" /> Stop
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={handleRun}
                className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
                style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
              >
                <Play size={13} /> Run File
              </button>
              <button
                type="button"
                onClick={handleSubmit}
                className="text-xs font-semibold px-3.5 py-1.5 rounded-lg flex items-center gap-1.5 cursor-pointer"
                style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
              >
                <Trophy size={13} /> Submit &amp; Grade
              </button>
            </>
          )}
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0 overflow-hidden">
        {/* Left Info Pane */}
        <aside
          className="lg:col-span-4 border-b lg:border-b-0 lg:border-r flex flex-col min-h-[260px] lg:min-h-0"
          style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
        >
          <div className="flex border-b px-2 overflow-x-auto shrink-0" style={{ borderColor: 'var(--border)' }} role="tablist" aria-label="Problem details">
            <button type="button" role="tab" aria-selected={leftTab === 'statement'} onClick={() => setLeftTab('statement')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
              Problem
            </button>
            <button type="button" role="tab" aria-selected={leftTab === 'data'} onClick={() => setLeftTab('data')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
              Data
            </button>
            {problem.track === 'simulator' && (
              <button type="button" role="tab" aria-selected={leftTab === 'diagnosis'} onClick={() => setLeftTab('diagnosis')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
                Diagnosis ({diagChecked.length}/{problem.diagnosis_items?.length || 0})
              </button>
            )}
            {problem.track === 'arena' && (
              <button type="button" role="tab" aria-selected={leftTab === 'pareto'} onClick={() => setLeftTab('pareto')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
                Pareto
              </button>
            )}
            <button type="button" role="tab" aria-selected={leftTab === 'hints'} onClick={() => setLeftTab('hints')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
              Hints
            </button>
            <button type="button" role="tab" aria-selected={leftTab === 'editorial'} onClick={() => setLeftTab('editorial')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
              Editorial
            </button>
            <button type="button" role="tab" aria-selected={leftTab === 'notes'} onClick={() => setLeftTab('notes')} className="bb-tab text-xs font-medium px-2.5 py-2 cursor-pointer">
              Notes
            </button>
          </div>

          <div className="p-4 flex-1 overflow-y-auto space-y-3">
            {/* Constraint Shift Alert */}
            {problem.constraint_shift && (result?.constraint_shift_triggered || progress?.status === 'solved') && (
              <div
                className="p-3 rounded-xl border text-xs space-y-1"
                style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)', color: 'var(--warn)' }}
              >
                <div className="font-bold flex items-center gap-1.5">
                  <AlertTriangle size={14} /> {problem.constraint_shift.title}
                </div>
                <p style={{ color: 'var(--text)' }}>{problem.constraint_shift.description}</p>
              </div>
            )}

            {leftTab === 'statement' && (
              <div className="bb-prose" dangerouslySetInnerHTML={{ __html: statementHtml }} />
            )}

            {leftTab === 'data' && (
              <DataPreviewTab problem={problem} files={files} pyodideIndexUrl={settings.pyodideIndexUrl} />
            )}

            {leftTab === 'diagnosis' && problem.diagnosis_items && (
              <div className="space-y-3">
                <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                  Check every root cause you found before submitting. Your primary Diagnosis Score is measured automatically by how many single-bug mutants your <code>{problem.diagnosis_file}</code> kills!
                </p>
                {problem.diagnosis_items.map((item) => {
                  const checked = diagChecked.includes(item.id);
                  return (
                    <label
                      key={item.id}
                      className="flex items-start gap-2.5 p-3 rounded-xl border text-xs cursor-pointer"
                      style={{
                        background: checked ? 'var(--accent-soft)' : 'var(--surface-2)',
                        borderColor: checked ? 'var(--accent)' : 'var(--border)',
                      }}
                    >
                      <input type="checkbox" checked={checked} onChange={() => toggleDiag(item.id)} className="mt-0.5" />
                      <div>
                        <div className="font-medium">{item.label}</div>
                        <div className="font-mono text-[11px] mt-0.5" style={{ color: 'var(--muted)' }}>
                          Suspect file: {item.file}
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            )}

            {leftTab === 'pareto' && (
              <div className="space-y-3">
                <p className="text-xs" style={{ color: 'var(--muted)' }}>
                  Trade off {pareto?.yLabel} against {pareto?.xLabel}. Aim for the dashed <strong>Gold Zone</strong> (top-left).
                </p>
                <div className="p-2 rounded-xl border" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  {pareto && <ParetoScatterChart points={paretoPoints} config={pareto} />}
                </div>
                {progress?.bestMetrics && (
                  <div className="grid grid-cols-2 gap-2 text-xs">
                    {paretoMetrics.map((k) => (
                      <div key={k} className="p-2.5 rounded-lg border" style={{ borderColor: 'var(--border)' }}>
                        <div className="text-[10px] uppercase" style={{ color: 'var(--muted)' }}>{k.replace(/_/g, ' ')}</div>
                        <div className="font-mono font-bold text-sm">{String(progress.bestMetrics?.[k] ?? '—')}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {leftTab === 'hints' && (
              <div className="space-y-3">
                {hintSections.slice(0, hintsShown).map((sec, idx) => (
                  <div
                    key={idx}
                    className="bb-prose p-3 rounded-xl border"
                    style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                    dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(sec) }}
                  />
                ))}
                {hintsShown < hintSections.length ? (
                  <button
                    type="button"
                    onClick={() => setHintsShown((h) => h + 1)}
                    className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer"
                    style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                  >
                    Reveal Hint {hintsShown + 1} of {hintSections.length}
                  </button>
                ) : (
                  <p className="text-xs" style={{ color: 'var(--muted)' }}>All hints revealed.</p>
                )}
              </div>
            )}

            {leftTab === 'editorial' && (
              editorialRevealed ? (
                <div className="space-y-4">
                  <div className="bb-prose" dangerouslySetInnerHTML={{ __html: editorialHtml }} />
                  {problem.visualizer && <ConceptVisualizer kind={problem.visualizer} compact />}
                </div>
              ) : (
                <div className="p-4 rounded-xl border text-center space-y-2.5" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  <p className="text-xs" style={{ color: 'var(--muted)' }}>
                    The editorial unlocks automatically after solving, or reveal it anytime for learning.
                  </p>
                  <button
                    type="button"
                    onClick={() => setEditorialRevealed(true)}
                    className="text-xs font-semibold px-3 py-1.5 rounded-lg border cursor-pointer"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  >
                    Reveal Editorial
                  </button>
                </div>
              )
            )}

            {leftTab === 'notes' && (
              <textarea
                rows={14}
                value={progress?.notes || ''}
                onChange={(e) => onSaveNotes(e.target.value)}
                placeholder="Personal notes, edge cases, and lessons learned (auto-saved to IndexedDB & synced via GitHub)..."
                className="w-full p-3 rounded-lg border text-xs font-mono"
                style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
              />
            )}
          </div>
        </aside>

        {/* Right: Multi-File Editor + Output Drawer */}
        <section className="lg:col-span-8 flex flex-col min-h-0 overflow-hidden">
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
                    {isModified && <span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent)' }} title="Modified" />}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1 shrink-0 pr-1">
              <button
                type="button"
                aria-pressed={diffMode}
                onClick={() => setDiffMode((d) => !d)}
                className="text-[11px] font-medium px-2 py-1 rounded border flex items-center gap-1 cursor-pointer"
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
                className="text-[11px] font-medium px-2 py-1 rounded flex items-center gap-1 cursor-pointer"
                style={{ color: 'var(--muted)' }}
                title="Reset all files to starter code"
              >
                <RotateCcw size={12} /> Reset
              </button>
            </div>
          </div>

          {/* Optional Diff Mode Caption Bar */}
          {diffMode && (
            <div
              className="grid grid-cols-2 px-3 py-1 text-[10.5px] font-mono border-b shrink-0"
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
              isDark={isDark}
              language={activeFile.endsWith('.json') ? 'json' : 'python'}
              onChange={(nextVal) => onFilesChange({ ...files, [activeFile]: nextVal })}
            />
          </div>

          {/* Bottom Output & Grading Drawer */}
          <div
            className="h-[245px] shrink-0 border-t flex flex-col"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            <div
              className="flex items-center justify-between gap-2 px-3 border-b shrink-0"
              style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}
            >
              <div className="flex items-center">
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
              <div className="flex items-center gap-2 text-[11px] font-mono truncate" style={{ color: 'var(--muted)' }}>
                {result?.relativeSpeed !== undefined && (
                  <span className="px-1.5 py-0.5 rounded" style={{ background: 'var(--surface)', color: 'var(--text)' }}>
                    {result.relativeSpeed}x ref ({result.elapsedMs} ms)
                  </span>
                )}
                <span className="truncate flex items-center gap-1.5">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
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
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-3 text-xs space-y-2.5">
              {outTab === 'checks' ? (
                result ? (
                  <>
                    <div
                      className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg border"
                      style={{
                        background: result.passed ? 'var(--ok-bg)' : 'var(--danger-bg)',
                        borderColor: result.passed ? 'var(--ok)' : 'var(--danger)',
                        color: result.passed ? 'var(--ok)' : 'var(--danger)',
                      }}
                    >
                      <span className="font-bold flex items-center gap-1.5">
                        {result.passed ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
                        {result.summary}
                      </span>
                      <span className="font-mono font-bold">
                        Score: {result.score}/100 {result.source === 'colab-kaggle' ? '· Remote Receipt' : '· Worker B'}
                      </span>
                    </div>

                    {result.passed && onRateReview && (
                      <div className="flex flex-wrap items-center gap-1.5 px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                        <span className="text-[11px] font-medium mr-1" style={{ color: 'var(--muted)' }}>Schedule SM-2 Review:</span>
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
                            className="text-[10.5px] font-semibold px-2 py-0.5 rounded border cursor-pointer"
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
                          className="flex items-start gap-2 px-2.5 py-2 rounded-lg border"
                          style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}
                        >
                          {chk.passed ? (
                            <CheckCircle2 size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--ok)' }} />
                          ) : (
                            <XCircle size={13} className="shrink-0 mt-0.5" style={{ color: 'var(--danger)' }} />
                          )}
                          <div className="min-w-0">
                            <div className="font-medium leading-tight">{chk.name}</div>
                            <div className="font-mono text-[11px] truncate" style={{ color: 'var(--muted)' }}>
                              {chk.message}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>

                    {result.diagnosis && (
                      <div className="pt-2 border-t space-y-2" style={{ borderColor: 'var(--border)' }}>
                        <div className="flex items-center justify-between">
                          <span className="font-semibold flex items-center gap-1.5">
                            <ShieldAlert size={13} style={{ color: 'var(--accent)' }} />
                            Diagnosis Score (Mutant Kill Rate): {result.diagnosis.killedCount}/{result.diagnosis.totalMutants} ({result.diagnosis.killRate}%)
                          </span>
                          {!result.diagnosis.refPassed && (
                            <span className="text-[11px] font-medium" style={{ color: 'var(--danger)' }}>
                              Failed on clean ref: {result.diagnosis.refError}
                            </span>
                          )}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
                          {result.diagnosis.mutants.map((m) => (
                            <div
                              key={m.id}
                              className="px-2.5 py-1.5 rounded-lg border text-[11px]"
                              style={{
                                borderColor: m.killed ? 'var(--ok)' : 'var(--warn)',
                                background: m.killed ? 'var(--ok-bg)' : 'var(--warn-bg)',
                              }}
                            >
                              <div className="font-mono font-bold">{m.id}: {m.killed ? 'KILLED' : 'SURVIVED'}</div>
                              <div className="truncate opacity-85">{m.detail}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <p style={{ color: 'var(--muted)' }}>
                    Click <strong>Submit &amp; Grade</strong> to run your code in <strong>Worker A</strong> and verify outputs inside isolated <strong>Worker B</strong> — or click <strong>Colab / Kaggle</strong> to run on your own free GPU/CPU and import the receipt back.
                  </p>
                )
              ) : outTab === 'tests' ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px]" style={{ color: 'var(--muted)' }}>
                      Run custom Python assertions against your workspace inside sandboxed Worker A.
                    </span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleRunCustomTests}
                      className="text-[11px] font-semibold px-2.5 py-1 rounded border cursor-pointer disabled:opacity-50"
                      style={{ background: 'var(--accent)', color: 'var(--accent-text)', borderColor: 'var(--accent)' }}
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
                    className="w-full p-2 rounded border text-[11px] font-mono"
                    style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}
                  />
                  {customTestOut && (
                    <div
                      className="p-2 rounded border font-mono text-[11px] whitespace-pre-wrap"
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
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
                  <div className="space-y-1.5 p-2.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                    <div className="flex items-center justify-between">
                      <span className="font-bold">Reproducibility Audit</span>
                      <button type="button" onClick={exportAuditJson} className="text-[10.5px] font-semibold px-2 py-0.5 rounded border cursor-pointer" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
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
                  <div className="space-y-1.5 p-2.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                    <div className="font-bold">AI Session Telemetry Log ({telemetryLog.length})</div>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={telemetryPrompt}
                        onChange={(e) => setTelemetryPrompt(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && addTelemetryEntry()}
                        placeholder="Log prompt / edit hypothesis..."
                        className="flex-1 px-2 py-1 rounded border text-[11px]"
                        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                      />
                      <button type="button" onClick={addTelemetryEntry} className="px-2.5 py-1 rounded border font-semibold cursor-pointer" style={{ background: 'var(--accent)', color: 'var(--accent-text)', borderColor: 'var(--accent)' }}>
                        Log
                      </button>
                    </div>
                    {telemetryLog.slice(0, 3).map((entry) => (
                      <div key={entry.ts} className="font-mono text-[10.5px] truncate" style={{ color: 'var(--muted)' }}>
                        {entry.note}
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="font-mono text-[11.5px] space-y-2 whitespace-pre-wrap">
                  {consoleOut.elapsedMs !== undefined && (
                    <div style={{ color: consoleOut.ok ? 'var(--ok)' : 'var(--danger)' }}>
                      Exit {consoleOut.ok ? 'OK' : 'ERR'} · {consoleOut.elapsedMs.toFixed(1)} ms
                    </div>
                  )}
                  {consoleOut.stdout && <div>{consoleOut.stdout}</div>}
                  {consoleOut.stderr && <div style={{ color: 'var(--danger)' }}>{consoleOut.stderr}</div>}
                  {!consoleOut.stdout && !consoleOut.stderr && (
                    <div style={{ color: 'var(--muted)' }}>No output yet. Click Run File to execute {activeFile} in the browser sandbox.</div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>
      </div>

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
