import { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Bookmark,
  CheckCircle2,
  Cloud,
  Cpu,
  Flame,
  GitBranch,
  Moon,
  Search,
  Shuffle,
  Sparkles,
  Sun,
  Trophy,
  Zap,
} from 'lucide-react';
import type {
  AppSettings,
  ExportBundle,
  GradeResult,
  Problem,
  ProblemProgress,
  ProblemSummary,
  SubmissionRecord,
  Track,
} from './types';
import {
  DEFAULT_SETTINGS,
  applyExportBundle,
  buildExportBundle,
  computeStreak,
  loadAllProgress,
  loadAllSubmissions,
  loadAllWorkspaces,
  loadSettings,
  saveProgress,
  saveSettings,
  saveSubmission,
  saveWorkspace,
} from './services/storage';
import { pushProgressToGitHub } from './services/githubSync';
import { isSlug } from './services/validate';
import { PROBLEMS, loadProblem, weeklyArena, weeklyRotation } from './services/problems';
import { ProgressBar, SkillRadarChart } from './components/Charts';
import { SyncModal } from './components/SyncModal';
import { SystemDesignView } from './components/SystemDesignView';

// The editor is by far the largest part of the app, so it loads when a problem is opened.
const WorkspaceView = lazy(() =>
  import('./components/WorkspaceView').then((m) => ({ default: m.WorkspaceView }))
);
const LabsView = lazy(() =>
  import('./components/LabsView').then((m) => ({ default: m.LabsView }))
);
const PracticeView = lazy(() =>
  import('./components/PracticeView').then((m) => ({ default: m.PracticeView }))
);

type ViewMode = 'dashboard' | 'problems' | 'arena' | 'labs' | 'practice' | 'workspace';

const TRACK_LABELS: Record<Track, string> = {
  gym: 'Gym',
  simulator: 'Flight Simulator',
  design: 'System Design',
  arena: 'Arena',
};

export function App() {
  const [view, setView] = useState<ViewMode>('dashboard');
  const [activeSlug, setActiveSlug] = useState<string | null>(null);
  const [progressMap, setProgressMap] = useState<Record<string, ProblemProgress>>({});
  const [workspaces, setWorkspaces] = useState<Record<string, Record<string, string>>>({});
  const [submissions, setSubmissions] = useState<SubmissionRecord[]>([]);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [syncOpen, setSyncOpen] = useState(false);
  const [boardEntries, setBoardEntries] = useState<{ handle: string; slug: string; score: number; exportedAt: string }[]>(() => {
    try {
      const raw = localStorage.getItem('bb-arena-board-v1');
      if (!raw) return [];
      const parsed: unknown = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((x): x is { handle: string; slug: string; score: number; exportedAt: string } =>
          Boolean(
            x &&
              typeof x === 'object' &&
              typeof (x as Record<string, unknown>).handle === 'string' &&
              isSlug((x as Record<string, unknown>).slug) &&
              typeof (x as Record<string, unknown>).score === 'number' &&
              Number.isFinite((x as Record<string, unknown>).score)
          )
        )
        .map((x) => ({
          handle: x.handle.slice(0, 40),
          slug: x.slug,
          score: Math.min(100, Math.max(0, x.score)),
          exportedAt: typeof x.exportedAt === 'string' ? x.exportedAt.slice(0, 40) : '',
        }))
        .slice(0, 50);
    } catch {
      return [];
    }
  });
  const [osDark, setOsDark] = useState<boolean>(() =>
    typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches
  );

  // Filters for Problem Browser
  const [searchQuery, setSearchQuery] = useState('');
  const [trackFilter, setTrackFilter] = useState<'all' | Track>('all');
  const [diffFilter, setDiffFilter] = useState<'all' | ProblemSummary['difficulty']>('all');
  const [onlyBookmarked, setOnlyBookmarked] = useState(false);
  const [onlyRevision, setOnlyRevision] = useState(false);

  // Load persisted IndexedDB data on startup
  useEffect(() => {
    Promise.all([
      loadAllProgress(),
      loadAllWorkspaces(),
      loadAllSubmissions(),
      loadSettings(),
    ]).then(([p, w, s, cfg]) => {
      setProgressMap(p);
      setWorkspaces(w);
      setSubmissions(s);
      setSettings(cfg);
    });
  }, []);

  // Track OS color scheme changes cleanly
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const handler = (e: MediaQueryListEvent) => setOsDark(e.matches);
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  // Sync theme override to <html data-theme="...">
  useEffect(() => {
    if (settings.theme === 'system') {
      delete document.documentElement.dataset.theme;
    } else {
      document.documentElement.dataset.theme = settings.theme;
    }
    try {
      localStorage.setItem('bb-theme', settings.theme);
    } catch {
      // ignore storage errors
    }
  }, [settings.theme]);

  const isDark = settings.theme === 'dark' || (settings.theme === 'system' && osDark);

  const activeSummary = PROBLEMS.find((p) => p.slug === activeSlug);
  const [activeProblem, setActiveProblem] = useState<Problem | null>(null);
  const [loadError, setLoadError] = useState('');

  useEffect(() => {
    if (!activeSlug) return;
    let current = true;
    setActiveProblem(null);
    setLoadError('');
    loadProblem(activeSlug).then(
      (p) => current && setActiveProblem(p),
      () => current && setLoadError('This problem could not be loaded. Check your connection and try again.')
    );
    return () => {
      current = false;
    };
  }, [activeSlug]);

  const weekly = useMemo(() => weeklyArena(), []);
  const rotating = useMemo(() => weeklyRotation(), []);

  const solvedCount = useMemo(
    () => Object.values(progressMap).filter((p) => p.status === 'solved').length,
    [progressMap]
  );

  const revisionDueCount = useMemo(() => {
    const nowIso = new Date().toISOString();
    return PROBLEMS.filter((p) => {
      const rev = progressMap[p.slug]?.nextReviewAt;
      return Boolean(rev && rev <= nowIso);
    }).length;
  }, [progressMap]);

  const streak = useMemo(() => computeStreak(submissions), [submissions]);

  const trackStats = useMemo(() => {
    const tracks: Track[] = ['gym', 'simulator', 'design', 'arena'];
    return tracks.map((t) => {
      const list = PROBLEMS.filter((p) => p.track === t);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      return {
        track: t,
        label: TRACK_LABELS[t],
        solved,
        total: list.length,
        pct: list.length ? Math.round((100 * solved) / list.length) : 0,
      };
    });
  }, [progressMap]);

  const radarData = useMemo(() => {
    const domains = Array.from(new Set(PROBLEMS.map((p) => p.domain)));
    return domains.map((domain) => {
      const list = PROBLEMS.filter((p) => p.domain === domain);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      const bestAvg =
        list.reduce((acc, p) => acc + (progressMap[p.slug]?.bestScore || 0), 0) / Math.max(1, list.length);
      return { label: domain, value: Math.max(10, bestAvg), solved, total: list.length };
    });
  }, [progressMap]);

  const weakestDomain = useMemo(() => {
    const domains = Array.from(new Set(PROBLEMS.map((p) => p.domain)));
    let weakest = domains[0] || '';
    let lowestScore = Infinity;
    for (const d of domains) {
      const list = PROBLEMS.filter((p) => p.domain === d);
      const unsolved = list.filter((p) => progressMap[p.slug]?.status !== 'solved').length;
      if (unsolved === 0) continue;
      const avgBest = list.reduce((s, p) => s + (progressMap[p.slug]?.bestScore || 0), 0) / list.length;
      if (avgBest < lowestScore) {
        lowestScore = avgBest;
        weakest = d;
      }
    }
    return weakest;
  }, [progressMap]);

  const nextProblem = useMemo(() => {
    return (
      PROBLEMS.find((p) => p.domain === weakestDomain && progressMap[p.slug]?.status !== 'solved') ||
      PROBLEMS.find((p) => progressMap[p.slug]?.status !== 'solved' && p.track === 'gym') ||
      PROBLEMS.find((p) => progressMap[p.slug]?.status !== 'solved') ||
      PROBLEMS[0]
    );
  }, [progressMap, weakestDomain]);

  const filteredProblems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const nowIso = new Date().toISOString();
    return PROBLEMS.filter((p) => {
      if (trackFilter !== 'all' && p.track !== trackFilter) return false;
      if (diffFilter !== 'all' && p.difficulty !== diffFilter) return false;
      if (onlyBookmarked && !progressMap[p.slug]?.bookmarked) return false;
      if (onlyRevision) {
        const rev = progressMap[p.slug]?.nextReviewAt;
        if (!rev || rev > nowIso) return false;
      }
      if (q) {
        const hay = `${p.title} ${p.domain} ${p.summary} ${p.tags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [searchQuery, trackFilter, diffFilter, onlyBookmarked, onlyRevision, progressMap]);

  const openProblem = (slug: string) => {
    setActiveSlug(slug);
    setView('workspace');
  };

  const openRandom = () => {
    const pick = PROBLEMS[Math.floor(Math.random() * PROBLEMS.length)];
    if (pick) openProblem(pick.slug);
  };

  const handleSaveSettings = async (next: AppSettings) => {
    setSettings(next);
    await saveSettings(next);
  };

  const handleFilesChange = (slug: string, nextFiles: Record<string, string>) => {
    setWorkspaces((prev) => ({ ...prev, [slug]: nextFiles }));
    void saveWorkspace(slug, nextFiles);
  };

  const upsertProgress = async (slug: string, patch: Partial<ProblemProgress>) => {
    const prev = progressMap[slug] || {
      slug,
      status: 'unstarted' as const,
      bestScore: 0,
      attempts: 0,
      bookmarked: false,
      notes: '',
    };
    const next: ProblemProgress = { ...prev, ...patch };
    setProgressMap((m) => ({ ...m, [slug]: next }));
    await saveProgress(next);
  };

  const handleGraded = async (problem: Problem, res: GradeResult, diagnosisChecked?: string[]) => {
    const now = new Date();
    const nowIso = now.toISOString();
    const prev = progressMap[problem.slug];
    const alreadySolved = prev?.status === 'solved';
    const isSolved = alreadySolved || res.passed;
    const bestScore = Math.max(prev?.bestScore || 0, res.score);
    const nextReview = new Date(now.getTime() + (res.passed ? 3 : 1) * 86400_000).toISOString();

    const sub: SubmissionRecord = {
      id: `${problem.slug}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      problemSlug: problem.slug,
      timestamp: nowIso,
      status: res.passed ? 'passed' : 'failed',
      score: res.score,
      summary: res.summary,
      elapsedMs: res.elapsedMs,
      relativeSpeed: res.relativeSpeed,
      diagnosisKillRate: res.diagnosis?.killRate,
      metrics: res.metrics,
      source: res.source || 'pyodide',
    };
    setSubmissions((old) => [sub, ...old].slice(0, 200));
    await saveSubmission(sub);

    await upsertProgress(problem.slug, {
      status: isSolved ? 'solved' : 'attempted',
      bestScore,
      attempts: (prev?.attempts || 0) + 1,
      lastAttemptAt: nowIso,
      solvedAt: prev?.solvedAt || (res.passed ? nowIso : undefined),
      nextReviewAt: nextReview,
      bestMetrics: res.score >= (prev?.bestScore || 0) ? res.metrics : prev?.bestMetrics,
      diagnosisChecked: diagnosisChecked ?? prev?.diagnosisChecked,
    });

    // Optional zero-cost auto-sync directly to the user's own GitHub!
    if (settings.github.autoSync && settings.github.token) {
      try {
        const bundle = await buildExportBundle();
        const synced = await pushProgressToGitHub(settings.github, bundle);
        const nextSettings: AppSettings = {
          ...settings,
          github: {
            ...settings.github,
            ...(synced.updatedConfig || {}),
            lastSyncedAt: new Date().toISOString(),
            lastStatus: 'Auto-synced',
          },
        };
        setSettings(nextSettings);
        await saveSettings(nextSettings);
      } catch {
        // Keep local run successful even if offline
      }
    }
  };

  const handleBundleImported = async (bundle: ExportBundle) => {
    await applyExportBundle(bundle);
    setProgressMap(bundle.progress);
    setWorkspaces(bundle.workspaces);
    setSubmissions(bundle.submissions);
  };

  const handleResetAll = async () => {
    setProgressMap({});
    setWorkspaces({});
    setSubmissions([]);
  };

  const cycleTheme = () => {
    const nextTheme = isDark ? 'light' : 'dark';
    void handleSaveSettings({ ...settings, theme: nextTheme });
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header
        className="sticky top-0 z-20 h-14 border-b px-4 flex items-center justify-between gap-3 shrink-0"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center gap-5 min-w-0">
          <button
            type="button"
            onClick={() => setView('dashboard')}
            className="flex items-center gap-2 font-bold text-sm tracking-tight cursor-pointer shrink-0"
          >
            <img src="./favicon.svg" alt="" className="w-6 h-6 rounded-md" />
            <span>BeyondBaseline</span>
          </button>

          <nav className="flex items-center gap-1 overflow-x-auto" aria-label="Primary navigation">
            {([
              ['dashboard', 'Dashboard'],
              ['problems', 'Problems'],
              ['arena', 'Arena'],
              ['labs', 'Labs'],
              ['practice', 'Practice'],
            ] as const).map(([key, label]) => {
              const active =
                view === key ||
                (view === 'workspace' &&
                  ((activeSummary?.track === 'arena' && key === 'arena') ||
                    (activeSummary?.track !== 'arena' && key === 'problems')));
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setView(key)}
                  className="text-xs font-medium px-3 py-1.5 rounded-lg cursor-pointer whitespace-nowrap"
                  style={{
                    background: active ? 'var(--accent-soft)' : 'transparent',
                    color: active ? 'var(--accent)' : 'var(--muted)',
                    fontWeight: active ? 600 : 500,
                  }}
                >
                  {label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setSyncOpen(true)}
            className="text-xs font-medium px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
            style={{
              background: settings.github.token ? 'var(--ok-bg)' : 'var(--surface-2)',
              borderColor: settings.github.token ? 'var(--ok)' : 'var(--border)',
              color: settings.github.token ? 'var(--ok)' : 'var(--text)',
            }}
            title="Configure BYO-GitHub Progress Sync & local settings"
          >
            {settings.github.token ? <GitBranch size={13} /> : <Cloud size={13} />}
            <span className="hidden sm:inline">{settings.github.token ? 'GitHub Synced' : 'GitHub Sync'}</span>
          </button>
          <button
            type="button"
            onClick={cycleTheme}
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {isDark ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1">
        {view === 'workspace' && !activeProblem ? (
          <p className="p-6 text-sm" role="status" style={{ color: loadError ? 'var(--danger)' : 'var(--muted)' }}>
            {loadError || 'Loading problem...'}
          </p>
        ) : view === 'workspace' && activeProblem ? (
          activeProblem.track === 'design' ? (
            <SystemDesignView
              problem={activeProblem}
              progress={progressMap[activeProblem.slug]}
              onBack={() => setView('problems')}
              onGraded={(r) => void handleGraded(activeProblem, r)}
              onToggleBookmark={() =>
                void upsertProgress(activeProblem.slug, {
                  bookmarked: !progressMap[activeProblem.slug]?.bookmarked,
                })
              }
              onSaveNotes={(notes) => void upsertProgress(activeProblem.slug, { notes })}
            />
          ) : (
            <Suspense
              fallback={
                <p className="p-6 text-sm" role="status" style={{ color: 'var(--muted)' }}>
                  Loading editor...
                </p>
              }
            >
            <WorkspaceView
              key={activeProblem.slug}
              problem={activeProblem}
              files={workspaces[activeProblem.slug] || activeProblem.workspace}
              progress={progressMap[activeProblem.slug]}
              settings={settings}
              isDark={isDark}
              onBack={() => setView('problems')}
              onFilesChange={(nextFiles) => handleFilesChange(activeProblem.slug, nextFiles)}
              onGraded={(r, diag) => void handleGraded(activeProblem, r, diag)}
              onToggleBookmark={() =>
                void upsertProgress(activeProblem.slug, {
                  bookmarked: !progressMap[activeProblem.slug]?.bookmarked,
                })
              }
              onSaveNotes={(notes) => void upsertProgress(activeProblem.slug, { notes })}
              onSaveDiagnosisChecklist={(checked) =>
                void upsertProgress(activeProblem.slug, { diagnosisChecked: checked })
              }
              onRateReview={(days) =>
                void upsertProgress(activeProblem.slug, {
                  nextReviewAt: new Date(Date.now() + days * 86400_000).toISOString(),
                })
              }
              onOpenSyncSettings={() => setSyncOpen(true)}
            />
            </Suspense>
          )
        ) : view === 'dashboard' ? (
          <div className="max-w-7xl mx-auto px-4 py-6 space-y-6">
            {/* Zero-Cost Hero Banner */}
            <section
              className="rounded-2xl border p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-5"
              style={{
                background: 'var(--surface)',
                borderColor: 'var(--border)',
              }}
            >
              <div className="space-y-2 max-w-2xl">
                <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-1 rounded-full" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
                  <Sparkles size={12} /> $0 Infrastructure · Runs on Your Device, GitHub &amp; Colab/Kaggle
                </div>
                <h1 className="text-2xl font-bold tracking-tight">
                  Master ML engineering beyond AI baselines.
                </h1>
                <p className="text-sm leading-relaxed" style={{ color: 'var(--muted)' }}>
                  Build core math from scratch, diagnose silent bugs in multi-file repos with mutant-killing tests, size real systems, and compete along multi-objective Pareto frontiers — with zero mandatory accounts, servers, or GPU bills.
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => openProblem(nextProblem.slug)}
                    className="text-xs font-semibold px-4 py-2.5 rounded-lg flex items-center gap-1.5 cursor-pointer max-w-[380px]"
                    style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
                  >
                    <Zap size={14} className="shrink-0" />
                    <span className="truncate">Continue: {nextProblem.title}</span>
                  </button>
                  <button
                    type="button"
                    onClick={openRandom}
                    className="text-xs font-medium px-3.5 py-2.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
                    style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                  >
                    <Shuffle size={14} /> Random Problem
                  </button>
                  <button
                    type="button"
                    onClick={() => setSyncOpen(true)}
                    className="text-xs font-medium px-3.5 py-2.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  >
                    <GitBranch size={14} /> {settings.github.token ? 'Manage GitHub Sync' : 'Connect Your GitHub'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3 shrink-0">
                <div className="rounded-xl border p-3.5 text-center min-w-[96px]" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  <div className="text-2xl font-bold tabular-nums">{solvedCount}/{PROBLEMS.length}</div>
                  <div className="text-[11px] font-medium" style={{ color: 'var(--muted)' }}>Solved</div>
                </div>
                <div className="rounded-xl border p-3.5 text-center min-w-[96px]" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  <div className="text-2xl font-bold tabular-nums flex items-center justify-center gap-1">
                    <Flame size={18} style={{ color: streak > 0 ? 'var(--warn)' : 'var(--muted)' }} />
                    {streak}
                  </div>
                  <div className="text-[11px] font-medium" style={{ color: 'var(--muted)' }}>Day Streak</div>
                </div>
                <div className="rounded-xl border p-3.5 text-center min-w-[96px]" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
                  <div className="text-2xl font-bold tabular-nums">{submissions.length}</div>
                  <div className="text-[11px] font-medium" style={{ color: 'var(--muted)' }}>
                    {submissions.length === 1 ? 'Run' : 'Runs'}
                  </div>
                </div>
              </div>
            </section>

            {/* Zero-Cost Architecture Strip */}
            <section className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {[
                {
                  icon: <Cpu size={16} style={{ color: 'var(--accent)' }} />,
                  title: 'Dual-Worker Browser Python',
                  desc: 'Worker A executes your code with hard timeout termination; isolated Worker B grades hidden tests in Pyodide WASM.',
                },
                {
                  icon: <GitBranch size={16} style={{ color: 'var(--accent)' }} />,
                  title: 'Your Own GitHub Storage',
                  desc: 'Progress lives in IndexedDB offline and syncs directly to your private GitHub repo or Gist with zero backend database.',
                },
                {
                  icon: <Activity size={16} style={{ color: 'var(--accent)' }} />,
                  title: 'Colab & Kaggle GPU Offload',
                  desc: 'One-click .ipynb export + Kaggle metadata bundle to train heavy models on free T4/P100 GPUs and import receipts back.',
                },
              ].map((card) => (
                <div
                  key={card.title}
                  className="rounded-xl border p-4 space-y-1.5"
                  style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                >
                  <div className="text-xs font-semibold flex items-center gap-2">
                    {card.icon} {card.title}
                  </div>
                  <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                    {card.desc}
                  </p>
                </div>
              ))}
            </section>

            {/* Rotating Weekly Local Challenge Banner */}
            {rotating.problem && (
              <section
                className="rounded-xl border px-4 py-3 flex flex-wrap items-center justify-between gap-3"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <span className="text-[10px] font-bold uppercase px-2 py-1 rounded shrink-0" style={{ background: 'var(--gold-bg)', color: 'var(--gold)' }}>
                    Weekly Rotation
                  </span>
                  <div className="min-w-0 text-xs">
                    <div className="font-semibold truncate">{rotating.modeLabel}: {rotating.problem.title}</div>
                    <div className="text-[11px]" style={{ color: 'var(--muted)' }}>
                      Ends {rotating.endsAt.toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })} · 100% deterministic local schedule
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => openProblem(rotating.problem!.slug)}
                  className="text-xs font-semibold px-3 py-1.5 rounded-lg border cursor-pointer shrink-0"
                  style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                >
                  Open Weekly Challenge
                </button>
              </section>
            )}

            {/* Progress + Skill Radar + Recent Runs */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-4 rounded-xl border p-5 space-y-4" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <h2 className="text-sm font-semibold">Track Progress</h2>
                <div className="space-y-3">
                  {trackStats.map((t) => (
                    <ProgressBar key={t.track} label={t.label} value={t.solved} max={t.total} />
                  ))}
                </div>
              </div>

              <div className="lg:col-span-4 rounded-xl border p-5 space-y-2" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <h2 className="text-sm font-semibold">Skill Radar</h2>
                <SkillRadarChart data={radarData} />
              </div>

              <div className="lg:col-span-4 rounded-xl border p-5 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <h2 className="text-sm font-semibold">Recent Submissions</h2>
                {submissions.length === 0 ? (
                  <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                    No submissions yet. Solve a Gym primitive or audit a Flight Simulator repo to log your first local run.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {submissions.slice(0, 5).map((s) => (
                      <li
                        key={s.id}
                        className="flex items-center justify-between gap-2 text-xs p-2.5 rounded-lg border"
                        style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}
                      >
                        <button
                          type="button"
                          onClick={() => openProblem(s.problemSlug)}
                          className="text-left min-w-0 cursor-pointer"
                        >
                          <div className="font-semibold truncate">
                            {PROBLEMS.find((pr) => pr.slug === s.problemSlug)?.title || s.problemSlug}
                          </div>
                          <div className="text-[11px]" style={{ color: 'var(--muted)' }}>
                            {s.summary}
                          </div>
                        </button>
                        <span
                          className="text-[10px] font-bold px-2 py-0.5 rounded shrink-0"
                          style={{
                            background: s.status === 'passed' ? 'var(--ok-bg)' : 'var(--danger-bg)',
                            color: s.status === 'passed' ? 'var(--ok)' : 'var(--danger)',
                          }}
                        >
                          {s.score}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </div>
        ) : view === 'practice' ? (
          <Suspense
            fallback={
              <p className="p-6 text-sm" role="status" style={{ color: 'var(--muted)' }}>
                Loading practice &amp; reference...
              </p>
            }
          >
            <PracticeView
              problems={PROBLEMS}
              progressMap={progressMap}
              pyodideIndexUrl={settings.pyodideIndexUrl}
              onOpenProblem={openProblem}
            />
          </Suspense>
        ) : view === 'labs' ? (
          <Suspense
            fallback={
              <p className="p-6 text-sm" role="status" style={{ color: 'var(--muted)' }}>
                Loading interactive labs...
              </p>
            }
          >
            <LabsView />
          </Suspense>
        ) : view === 'arena' ? (
          <div className="max-w-7xl mx-auto px-4 py-6 space-y-5">
            <div className="space-y-1">
              <h1 className="text-xl font-bold flex items-center gap-2">
                <Trophy size={20} style={{ color: 'var(--gold)' }} /> Pareto Arena
              </h1>
              <p className="text-sm" style={{ color: 'var(--muted)' }}>
                AI-Allowed multi-objective optimization contests. Push past the baseline along F1, recall, latency ratio, and serialized model size simultaneously.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const arenaScores = PROBLEMS.filter((p) => p.track === 'arena').map((p) => ({
                    handle: settings.github.owner || 'local-learner',
                    slug: p.slug,
                    score: progressMap[p.slug]?.bestScore || 0,
                    exportedAt: new Date().toISOString(),
                  }));
                  const blob = new Blob([JSON.stringify({ schema: 'bb-leaderboard-v1', entries: arenaScores }, null, 2)], { type: 'application/json' });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = 'beyondbaseline-arena-receipt.json';
                  a.click();
                  URL.revokeObjectURL(url);
                }}
                className="text-xs font-medium px-3 py-1.5 rounded-lg border cursor-pointer"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              >
                Export Arena Receipt JSON
              </button>
              <label className="text-xs font-medium px-3 py-1.5 rounded-lg border cursor-pointer" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
                Import Peer Manifest
                <input
                  type="file"
                  accept=".json,application/json"
                  className="sr-only"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    file.text().then((txt) => {
                      if (txt.length > 200_000) return;
                      try {
                        const parsed: unknown = JSON.parse(txt);
                        const rawEntries =
                          parsed && typeof parsed === 'object' && Array.isArray((parsed as Record<string, unknown>).entries)
                            ? ((parsed as Record<string, unknown>).entries as unknown[])
                            : [];
                        const clean = rawEntries
                          .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
                          .filter((x) => typeof x.handle === 'string' && isSlug(x.slug) && typeof x.score === 'number' && Number.isFinite(x.score))
                          .map((x) => ({
                            handle: String(x.handle).slice(0, 40),
                            slug: String(x.slug),
                            score: Math.min(100, Math.max(0, Number(x.score))),
                            exportedAt: typeof x.exportedAt === 'string' && !Number.isNaN(Date.parse(x.exportedAt)) ? new Date(Date.parse(x.exportedAt)).toISOString() : '',
                          }))
                          .slice(0, 50);
                        if (clean.length === 0) return;
                        const merged = [...clean, ...boardEntries].sort((a, b) => b.score - a.score).slice(0, 50);
                        setBoardEntries(merged);
                        localStorage.setItem('bb-arena-board-v1', JSON.stringify(merged));
                      } catch {
                        // ignore invalid json
                      }
                    });
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {[...PROBLEMS.filter((p) => p.track === 'arena')]
                .sort((a, b) => Number(b === weekly.problem) - Number(a === weekly.problem))
                .map((p) => {
                const isWeekly = p === weekly.problem;
                const prog = progressMap[p.slug];
                return (
                  <div
                    key={p.slug}
                    className="rounded-2xl border p-5 space-y-4"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="text-[10px] font-bold uppercase px-2 py-0.5 rounded" style={{ background: 'var(--gold-bg)', color: 'var(--gold)' }}>
                          {isWeekly
                            ? `This week · ends ${weekly.endsAt.toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}`
                            : 'Practice'}
                        </span>
                        <h2 className="text-lg font-bold mt-2">{p.title}</h2>
                        <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--muted)' }}>{p.summary}</p>
                      </div>
                      {prog?.bestScore ? (
                        <div className="text-right shrink-0">
                          <div className="text-xl font-bold font-mono">{prog.bestScore}</div>
                          <div className="text-[10px]" style={{ color: 'var(--muted)' }}>Best Pareto</div>
                        </div>
                      ) : null}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => openProblem(p.slug)}
                        className="text-xs font-semibold px-4 py-2 rounded-lg cursor-pointer"
                        style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
                      >
                        Open Arena Workspace
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
            {boardEntries.length > 0 && (
              <div className="rounded-xl border p-4 space-y-2" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <h2 className="text-sm font-bold">Local Static Leaderboard (Imported Peer Receipts)</h2>
                <div className="bb-table-wrap rounded-lg border" style={{ borderColor: 'var(--border)' }}>
                  <table className="bb-table text-xs font-mono">
                    <thead>
                      <tr>
                        <th className="px-3 py-1.5 text-left">Learner</th>
                        <th className="px-3 py-1.5 text-left">Challenge</th>
                        <th className="px-3 py-1.5 text-right">Pareto Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {boardEntries.map((row, idx) => (
                        <tr key={`${row.handle}-${row.slug}-${idx}`} className="border-t" style={{ borderColor: 'var(--border)' }}>
                          <td className="px-3 py-1.5">{row.handle}</td>
                          <td className="px-3 py-1.5">{row.slug}</td>
                          <td className="px-3 py-1.5 text-right font-bold">{row.score}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        ) : (
          /* Problem Browser */
          <div className="max-w-7xl mx-auto px-4 py-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-xl font-bold">Problem Library</h1>
                <p className="text-xs" style={{ color: 'var(--muted)' }}>
                  {PROBLEMS.length} launch challenges validated by automated checks (starter fails, mutants fail, reference + alternative pass, deterministic).
                </p>
              </div>
              <button
                type="button"
                onClick={openRandom}
                className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              >
                <Shuffle size={13} /> Random Challenge
              </button>
            </div>

            {/* Filter Bar */}
            <div className="flex flex-wrap items-center gap-2 p-3 rounded-xl border" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <label className="relative flex-1 min-w-[200px]">
                <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2" style={{ color: 'var(--muted)' }} />
                <input
                  id="problem-search"
                  name="problem-search"
                  type="search"
                  placeholder="Search problems, tags, or domains..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-8 pr-3 py-1.5 rounded-lg border text-xs"
                  style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
                />
              </label>
              <select
                id="filter-track"
                name="filter-track"
                aria-label="Filter by track"
                value={trackFilter}
                onChange={(e) => setTrackFilter(e.target.value as 'all' | Track)}
                className="px-2.5 py-1.5 rounded-lg border text-xs"
                style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
              >
                <option value="all">All Tracks</option>
                <option value="gym">Gym</option>
                <option value="simulator">Flight Simulator</option>
                <option value="design">System Design</option>
                <option value="arena">Arena</option>
              </select>
              <select
                id="filter-difficulty"
                name="filter-difficulty"
                aria-label="Filter by difficulty"
                value={diffFilter}
                onChange={(e) => setDiffFilter(e.target.value as 'all' | Problem['difficulty'])}
                className="px-2.5 py-1.5 rounded-lg border text-xs"
                style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
              >
                <option value="all">All Difficulties</option>
                <option value="easy">Easy</option>
                <option value="medium">Medium</option>
                <option value="hard">Hard</option>
                <option value="expert">Expert</option>
              </select>
              <button
                type="button"
                onClick={() => setOnlyBookmarked((b) => !b)}
                className="text-xs px-2.5 py-1.5 rounded-lg border flex items-center gap-1 cursor-pointer"
                style={{
                  background: onlyBookmarked ? 'var(--accent-soft)' : 'var(--surface-2)',
                  borderColor: onlyBookmarked ? 'var(--accent)' : 'var(--border)',
                  color: onlyBookmarked ? 'var(--accent)' : 'var(--text)',
                }}
              >
                <Bookmark size={12} /> Bookmarked
              </button>
              <button
                type="button"
                onClick={() => setOnlyRevision((r) => !r)}
                className="text-xs px-2.5 py-1.5 rounded-lg border cursor-pointer"
                style={{
                  background: onlyRevision ? 'var(--warn-bg)' : 'var(--surface-2)',
                  borderColor: onlyRevision ? 'var(--warn)' : 'var(--border)',
                  color: onlyRevision ? 'var(--warn)' : 'var(--text)',
                }}
              >
                Revision Due{revisionDueCount > 0 ? ` (${revisionDueCount})` : ''}
              </button>
            </div>

            {/* Responsive Table */}
            <div
              tabIndex={0}
              role="region"
              aria-label="Problems list"
              className="bb-table-wrap rounded-xl border"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              <table className="bb-table text-xs">
                <thead>
                  <tr className="text-left" style={{ color: 'var(--muted)' }}>
                    <th className="px-4 py-3 font-semibold">Problem</th>
                    <th className="px-3 py-3 font-semibold">Track</th>
                    <th className="px-3 py-3 font-semibold">Domain</th>
                    <th className="px-3 py-3 font-semibold">Difficulty</th>
                    <th className="px-3 py-3 font-semibold">Status</th>
                    <th className="px-3 py-3 font-semibold text-right">Best</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredProblems.map((p) => {
                    const prog = progressMap[p.slug];
                    return (
                      <tr
                        key={p.slug}
                        className="border-t hover:opacity-95"
                        style={{ borderColor: 'var(--border)' }}
                      >
                        <th className="px-4 py-3 text-left font-normal">
                          <button
                            type="button"
                            onClick={() => openProblem(p.slug)}
                            className="text-left group cursor-pointer"
                          >
                            <div className="font-semibold text-[13px] group-hover:underline" style={{ color: 'var(--text)' }}>
                              {p.title}
                            </div>
                            <div className="text-[11px] line-clamp-1" style={{ color: 'var(--muted)' }}>
                              {p.summary}
                            </div>
                          </button>
                        </th>
                        <td className="px-3 py-3 whitespace-nowrap">
                          <span className="text-[11px] font-semibold px-2 py-0.5 rounded" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
                            {TRACK_LABELS[p.track]}
                          </span>
                        </td>
                        <td className="px-3 py-3 whitespace-nowrap" style={{ color: 'var(--muted)' }}>{p.domain}</td>
                        <td className="px-3 py-3 whitespace-nowrap capitalize font-medium">{p.difficulty}</td>
                        <td className="px-3 py-3 whitespace-nowrap">
                          {prog?.status === 'solved' ? (
                            <span className="inline-flex items-center gap-1 font-semibold" style={{ color: 'var(--ok)' }}>
                              <CheckCircle2 size={13} /> Solved
                            </span>
                          ) : prog?.status === 'attempted' ? (
                            <span style={{ color: 'var(--warn)' }}>Attempted</span>
                          ) : (
                            <span style={{ color: 'var(--muted)' }}>Unstarted</span>
                          )}
                        </td>
                        <td className="px-3 py-3 whitespace-nowrap text-right font-mono font-semibold">
                          {prog?.bestScore ? `${prog.bestScore}/100` : '—'}
                        </td>
                      </tr>
                    );
                  })}
                  {filteredProblems.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center" style={{ color: 'var(--muted)' }}>
                        No problems match your current filters.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>

      <SyncModal
        open={syncOpen}
        settings={settings}
        onClose={() => setSyncOpen(false)}
        onSaveSettings={handleSaveSettings}
        onBundleImported={handleBundleImported}
        onResetAll={handleResetAll}
      />
    </div>
  );
}

export default App;
