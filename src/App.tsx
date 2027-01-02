import { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import {
  Bookmark,
  CheckCircle2,
  Circle,
  CircleDot,
  Cloud,
  Flame,
  GitBranch,
  Medal,
  Menu,
  Moon,
  Search,
  Shuffle,
  Sun,
  Trophy,
  X,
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
  DRILLS_UPDATED_EVENT,
  applyExportBundle,
  buildExportBundle,
  computeStreak,
  loadAllProgress,
  loadAllSubmissions,
  loadAllWorkspaces,
  loadDrillActivity,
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
import { ErrorBoundary } from './components/ErrorBoundary';
import { DifficultyChip, TRACKS, TRACK_ORDER, TrackChip, trackColor } from './components/Ui';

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
const CurriculumView = lazy(() =>
  import('./components/CurriculumView').then((m) => ({ default: m.CurriculumView }))
);

const TOTAL_PRACTICE_DRILLS = 16; // 8 PythonDrills + 8 SqlDrills

type ViewMode = 'dashboard' | 'problems' | 'curriculum' | 'arena' | 'competitions' | 'labs' | 'practice' | 'workspace';

function readInitialRoute(): { view: ViewMode; slug: string | null } {
  if (typeof window === 'undefined') return { view: 'dashboard', slug: null };
  const h = window.location.hash.replace(/^#\/?/, '');
  if (h.startsWith('problems/')) {
    const slug = h.slice('problems/'.length);
    if (PROBLEMS.some((p) => p.slug === slug)) return { view: 'workspace', slug };
  }
  if (h === 'problems' || h === 'curriculum' || h === 'arena' || h === 'competitions' || h === 'labs' || h === 'practice' || h === 'dashboard') {
    return { view: h, slug: null };
  }
  return { view: 'dashboard', slug: null };
}

export function App() {
  const [view, setView] = useState<ViewMode>(() => readInitialRoute().view);
  const [activeSlug, setActiveSlug] = useState<string | null>(() => readInitialRoute().slug);
  const [progressMap, setProgressMap] = useState<Record<string, ProblemProgress>>({});
  const [workspaces, setWorkspaces] = useState<Record<string, Record<string, string>>>({});
  const [submissions, setSubmissions] = useState<SubmissionRecord[]>([]);
  const [drillActivity, setDrillActivity] = useState(() => loadDrillActivity());
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [syncOpen, setSyncOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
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

  // Keep streak and Practice Drills radar spoke in sync when drills pass
  useEffect(() => {
    const refresh = () => setDrillActivity(loadDrillActivity());
    refresh();
    window.addEventListener(DRILLS_UPDATED_EVENT, refresh);
    return () => window.removeEventListener(DRILLS_UPDATED_EVENT, refresh);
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

  const streak = useMemo(
    () => computeStreak([...submissions, ...drillActivity.passedDates]),
    [submissions, drillActivity.passedDates]
  );

  const trackStats = useMemo(() => {
    return TRACK_ORDER.map((t) => {
      const list = PROBLEMS.filter((p) => p.track === t);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      return {
        track: t,
        solved,
        total: list.length,
      };
    });
  }, [progressMap]);

  const radarData = useMemo(() => {
    const domains = Array.from(new Set(PROBLEMS.map((p) => p.domain)));
    const items = domains.map((domain) => {
      const list = PROBLEMS.filter((p) => p.domain === domain);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      const bestAvg =
        list.reduce((acc, p) => acc + (progressMap[p.slug]?.bestScore || 0), 0) / Math.max(1, list.length);
      return { label: domain, value: Math.max(10, bestAvg), solved, total: list.length };
    });
    const drillsSolved = Math.min(TOTAL_PRACTICE_DRILLS, drillActivity.pythonPassed + drillActivity.sqlPassed);
    items.push({
      label: 'Practice Drills',
      value: Math.max(10, Math.round((drillsSolved / TOTAL_PRACTICE_DRILLS) * 100)),
      solved: drillsSolved,
      total: TOTAL_PRACTICE_DRILLS,
    });
    return items;
  }, [progressMap, drillActivity.pythonPassed, drillActivity.sqlPassed]);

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
    void upsertProgress(slug, { updatedAt: new Date().toISOString() });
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
    const next: ProblemProgress = { ...prev, ...patch, updatedAt: patch.updatedAt ?? new Date().toISOString() };
    setProgressMap((m) => ({ ...m, [slug]: next }));
    await saveProgress(next);
  };

  const handleRevealHint = (slug: string, hintNumber: number) => {
    const prevCount = progressMap[slug]?.hintsRevealed ?? 0;
    if (hintNumber > prevCount) {
      void upsertProgress(slug, { hintsRevealed: hintNumber });
    }
  };

  const handleGiveUpEditorial = (slug: string) => {
    void upsertProgress(slug, { assisted: true });
  };

  const handleGraded = async (problem: Problem, res: GradeResult, diagnosisChecked?: string[]) => {
    const now = new Date();
    const nowIso = now.toISOString();
    const prev = progressMap[problem.slug];
    const alreadySolved = prev?.status === 'solved';
    // For Flight Simulator, Solved requires patch pass AND killing at least 2/3 of mutants.
    const diagOk =
      !res.diagnosis ||
      res.diagnosis.totalMutants === 0 ||
      res.diagnosis.killedCount >= Math.ceil((res.diagnosis.totalMutants * 2) / 3);
    const isSolved = alreadySolved || (res.passed && diagOk);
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
      assisted: prev?.assisted ? true : undefined,
      reproducibility: {
        seed: res.attemptSeed ?? problem.seed,
        artifactHash: '',
        runtimeLabel: res.source || 'pyodide',
        packages: problem.packages,
      },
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
      assisted: prev?.assisted,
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
    setDrillActivity(loadDrillActivity());
  };

  const handleResetAll = async () => {
    setProgressMap({});
    setWorkspaces({});
    setSubmissions([]);
    setDrillActivity({ passedDates: [], pythonPassed: 0, sqlPassed: 0 });
  };

  // Hash routing: refresh keeps current view/problem and Back/Forward work naturally.
  useEffect(() => {
    const applyHash = () => {
      const h = window.location.hash.replace(/^#\/?/, '');
      if (h.startsWith('problems/')) {
        const slug = h.slice('problems/'.length);
        if (PROBLEMS.some((p) => p.slug === slug)) {
          setActiveSlug(slug);
          setView('workspace');
          return;
        }
      }
      if (h === 'problems' || h === 'curriculum' || h === 'arena' || h === 'competitions' || h === 'labs' || h === 'practice' || h === 'dashboard') {
        setView(h);
      }
    };
    applyHash();
    window.addEventListener('hashchange', applyHash);
    return () => window.removeEventListener('hashchange', applyHash);
  }, []);

  useEffect(() => {
    const nextHash =
      view === 'workspace' && activeSlug
        ? `#/problems/${activeSlug}`
        : `#/${view}`;
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
    const pageLabel =
      view === 'workspace' && activeSummary
        ? `${activeSummary.title} — BeyondBaseline`
        : `${view.charAt(0).toUpperCase()}${view.slice(1)} — BeyondBaseline`;
    document.title = pageLabel;
  }, [view, activeSlug, activeSummary]);

  const cycleTheme = () => {
    const nextTheme = isDark ? 'light' : 'dark';
    void handleSaveSettings({ ...settings, theme: nextTheme });
  };

  return (
    <div className="min-h-screen flex flex-col">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-3 focus:py-2 focus:rounded-lg focus:text-xs focus:font-semibold"
        style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
      >
        Skip to content
      </a>
      {/* Top Navbar */}
      <header
        className="sticky top-0 z-20 h-14 border-b px-4 flex items-center justify-between gap-3 shrink-0"
        style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      >
        <div className="flex items-center gap-3 sm:gap-5 min-w-0">
          <button
            type="button"
            className="sm:hidden p-1.5 rounded-lg border cursor-pointer shrink-0"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            aria-label={mobileNavOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileNavOpen}
            onClick={() => setMobileNavOpen((o) => !o)}
          >
            {mobileNavOpen ? <X size={16} /> : <Menu size={16} />}
          </button>
          <button
            type="button"
            onClick={() => {
              setView('dashboard');
              setMobileNavOpen(false);
            }}
            className="flex items-center gap-2 font-bold text-sm tracking-tight cursor-pointer shrink-0"
          >
            <img src="./favicon.svg" alt="" className="w-6 h-6 rounded-md" />
            <span>BeyondBaseline</span>
          </button>

          <nav className="hidden sm:flex items-center gap-1 overflow-x-auto" aria-label="Primary navigation">
            {([
              ['dashboard', 'Dashboard'],
              ['problems', 'Problems'],
              ['curriculum', 'Curriculum'],
              ['arena', 'Arena'],
              ['competitions', 'Competitions'],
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
              background: settings.github.token && settings.github.lastSyncedAt ? 'var(--ok-bg)' : settings.github.token ? 'var(--warn-bg)' : 'var(--surface-2)',
              borderColor: settings.github.token && settings.github.lastSyncedAt ? 'var(--ok)' : settings.github.token ? 'var(--warn)' : 'var(--border)',
              color: settings.github.token && settings.github.lastSyncedAt ? 'var(--ok)' : settings.github.token ? 'var(--warn)' : 'var(--text)',
            }}
            title={
              settings.github.lastSyncedAt
                ? `Last synced: ${new Date(settings.github.lastSyncedAt).toLocaleString()}`
                : settings.github.token
                ? 'Token saved — not synced yet'
                : 'Configure BYO-GitHub Progress Sync & local settings'
            }
          >
            {settings.github.token ? <GitBranch size={13} /> : <Cloud size={13} />}
            <span className="hidden sm:inline">
              {settings.github.token && settings.github.lastSyncedAt
                ? 'Synced'
                : settings.github.token
                ? 'Not Synced Yet'
                : 'GitHub Sync'}
            </span>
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

      {mobileNavOpen && (
        <nav
          className="sm:hidden border-b px-3 py-2 grid grid-cols-2 gap-1.5 sticky top-14 z-10 shadow-md"
          style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          aria-label="Mobile navigation"
        >
          {([
            ['dashboard', 'Dashboard'],
            ['problems', 'Problems'],
            ['curriculum', 'Curriculum'],
            ['arena', 'Arena'],
            ['competitions', 'Competitions'],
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
                onClick={() => {
                  setView(key);
                  setMobileNavOpen(false);
                }}
                className="text-xs font-medium px-3 py-2 rounded-lg text-left cursor-pointer"
                style={{
                  background: active ? 'var(--accent-soft)' : 'var(--surface-2)',
                  color: active ? 'var(--accent)' : 'var(--text)',
                  fontWeight: active ? 600 : 500,
                }}
              >
                {label}
              </button>
            );
          })}
        </nav>
      )}

      {/* Main Content */}
      <main id="main-content" className="flex-1">
        <ErrorBoundary>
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
              onSaveSolutions={(patch) => void upsertProgress(activeProblem.slug, patch)}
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
              onSaveSolutions={(patch) => void upsertProgress(activeProblem.slug, patch)}
              onRevealHint={(n) => handleRevealHint(activeProblem.slug, n)}
              onGiveUpEditorial={() => handleGiveUpEditorial(activeProblem.slug)}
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
            <section className="bb-hero">
              {/* A learning curve rising past the dashed baseline, like the logo. */}
              <svg className="bb-hero-art" viewBox="0 0 1200 300" preserveAspectRatio="none" aria-hidden="true">
                <path d="M0 205H1200" stroke="#99f6e4" strokeWidth="1.5" strokeDasharray="6 8" vectorEffect="non-scaling-stroke" opacity="0.7" />
                <path
                  d="M0 290C170 285 250 262 360 250S520 262 610 205 790 128 880 118 1080 62 1200 28V300H0Z"
                  fill="#2dd4bf"
                  opacity="0.13"
                />
                <path
                  d="M0 290C170 285 250 262 360 250S520 262 610 205 790 128 880 118 1080 62 1200 28"
                  fill="none"
                  stroke="#5eead4"
                  strokeWidth="2.5"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
              <div className="relative p-6 sm:p-8 flex flex-col lg:flex-row lg:items-end justify-between gap-6">
                <div className="space-y-3 max-w-xl">
                  <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-balance">
                    Master ML engineering beyond AI baselines.
                  </h1>
                  <p className="text-sm leading-relaxed" style={{ color: '#ccfbf1' }}>
                    Write the algorithms, find the silent bugs, size the systems and pick the right model. Everything runs in your browser.
                  </p>
                  <div className="flex flex-wrap gap-2 pt-1">
                    <button type="button" onClick={() => openProblem(nextProblem.slug)} className="bb-hero-button bb-hero-button-main max-w-full">
                      <Zap size={15} className="shrink-0" />
                      <span className="truncate">{solvedCount > 0 ? 'Continue' : 'Start'}: {nextProblem.title}</span>
                    </button>
                    <button type="button" onClick={openRandom} className="bb-hero-button">
                      <Shuffle size={15} /> Random problem
                    </button>
                  </div>
                </div>
                <dl className="flex gap-2.5 shrink-0">
                  {[
                    ['Solved', `${solvedCount}/${PROBLEMS.length}`],
                    ['Day streak', streak],
                    [submissions.length === 1 ? 'Run' : 'Runs', submissions.length],
                  ].map(([label, value]) => (
                    <div key={label} className="bb-hero-stat flex flex-col-reverse">
                      <dt className="text-[11px]" style={{ color: '#ccfbf1' }}>{label}</dt>
                      <dd className="text-2xl font-bold tabular-nums flex items-center justify-center gap-1">
                        {label === 'Day streak' && streak > 0 && <Flame size={18} style={{ color: '#fbbf24' }} />}
                        {value}
                      </dd>
                    </div>
                  ))}
                </dl>
              </div>
            </section>

            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3" aria-label="Tracks">
              {trackStats.map((t) => (
                <button
                  key={t.track}
                  type="button"
                  onClick={() => {
                    setTrackFilter(t.track);
                    setView('problems');
                  }}
                  className="bb-card bb-track-card"
                  style={trackColor(t.track)}
                >
                  <span className="bb-track-icon">{TRACKS[t.track].icon}</span>
                  <span className="flex-1">
                    <span className="block text-sm font-semibold">{TRACKS[t.track].label}</span>
                    <span className="block text-xs mt-0.5" style={{ color: 'var(--muted)' }}>{TRACKS[t.track].blurb}</span>
                  </span>
                  <span className="block w-full">
                    <ProgressBar label="Solved" value={t.solved} max={t.total} color="var(--tc)" />
                  </span>
                </button>
              ))}
            </section>

            {/* Rotating Weekly Local Challenge Banner */}
            {rotating.problem && (
              <section
                className="bb-card px-4 py-3 flex flex-wrap items-center justify-between gap-3"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <span className="text-[10px] font-bold uppercase px-2 py-1 rounded shrink-0" style={{ background: 'var(--gold-bg)', color: 'var(--gold)' }}>
                    This week
                  </span>
                  <div className="min-w-0 text-xs">
                    <div className="font-semibold truncate">{rotating.modeLabel}: {rotating.problem.title}</div>
                    <div className="text-[11px]" style={{ color: 'var(--muted)' }}>
                      Ends {rotating.endsAt.toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => openProblem(rotating.problem!.slug)}
                  className="bb-btn shrink-0"
                >
                  Open challenge
                </button>
              </section>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="bb-card lg:col-span-5 p-5 space-y-2">
                <h2 className="text-sm font-semibold">Skills</h2>
                <SkillRadarChart data={radarData} />
              </div>

              <div className="bb-card lg:col-span-7 p-5 space-y-3">
                <h2 className="text-sm font-semibold">Recent submissions</h2>
                {submissions.length === 0 ? (
                  <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
                    Nothing here yet. Submit a solution and it will show up here.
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

            <p className="text-xs text-center" style={{ color: 'var(--muted)' }}>
              Free, with no account. Progress stays on this device or in{' '}
              <button type="button" onClick={() => setSyncOpen(true)} className="underline cursor-pointer">your own GitHub</button>
              , and heavy jobs can run on Colab or Kaggle.
            </p>
          </div>
        ) : view === 'competitions' ? (
          <div className="max-w-7xl mx-auto px-4 py-6 space-y-5">
            <h1 className="text-xl font-bold flex items-center gap-2">
              <Medal size={20} style={{ color: 'var(--gold)' }} /> Competitions
            </h1>
            {rotating.problem ? (
              <div className="bb-card p-6 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="text-[10px] font-bold uppercase px-2 py-0.5 rounded" style={{ background: 'var(--gold-bg)', color: 'var(--gold)' }}>
                      This Week · {rotating.modeLabel}
                    </span>
                    <h2 className="text-lg font-bold mt-2">{rotating.problem.title}</h2>
                    <p className="text-xs mt-1" style={{ color: 'var(--muted)' }}>
                      {rotating.problem.summary} Ends {rotating.endsAt.toLocaleString(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })} ({rotating.endsAt.toLocaleDateString('en-GB', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' })} UTC).
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => openProblem(rotating.problem!.slug)}
                    className="text-xs font-semibold px-4 py-2 rounded-lg cursor-pointer"
                    style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
                  >
                    Open Weekly Challenge
                  </button>
                </div>
                <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
                  Honour-system local rotation: no global server ranking is run so hosting stays at $0.
                </p>
              </div>
            ) : (
              <div className="bb-card px-6 py-20 text-center text-sm" style={{ color: 'var(--muted)' }}>
                No active weekly rotation available.
              </div>
            )}
          </div>
        ) : view === 'curriculum' ? (
          <Suspense
            fallback={
              <p className="p-6 text-sm" role="status" style={{ color: 'var(--muted)' }}>
                Loading curriculum map...
              </p>
            }
          >
            <CurriculumView
              problems={PROBLEMS}
              progressMap={progressMap}
              onSelectDomain={(domain) => {
                setSearchQuery(domain);
                setTrackFilter('all');
                setView('problems');
              }}
              onOpenProblem={openProblem}
            />
          </Suspense>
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
                    className="bb-card p-5 space-y-4"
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
                <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
                  Honour-system only — receipts are checksum-checked against copy/paste corruption, not server-verified.
                </p>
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
                <h1 className="text-xl font-bold">Problems</h1>
                <p className="text-xs" style={{ color: 'var(--muted)' }}>
                  {solvedCount} of {PROBLEMS.length} solved
                </p>
              </div>
              <button
                type="button"
                onClick={openRandom}
                className="bb-btn"
              >
                <Shuffle size={13} /> Random problem
              </button>
            </div>

            <div className="flex gap-2 overflow-x-auto py-1" role="group" aria-label="Filter by track">
              <button type="button" aria-pressed={trackFilter === 'all'} onClick={() => setTrackFilter('all')} className="bb-pill">
                All <span style={{ color: 'var(--muted)' }}>{PROBLEMS.length}</span>
              </button>
              {trackStats.map((t) => (
                <button
                  key={t.track}
                  type="button"
                  aria-pressed={trackFilter === t.track}
                  onClick={() => setTrackFilter(t.track)}
                  className="bb-pill"
                  style={trackColor(t.track)}
                >
                  <span className="bb-dot" /> {TRACKS[t.track].label} <span style={{ color: 'var(--muted)' }}>{t.total}</span>
                </button>
              ))}
            </div>

            {/* Filter Bar */}
            <div className="bb-card flex flex-wrap items-center gap-2 p-3">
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
              className="bb-card bb-table-wrap"
            >
              <table className="bb-table text-xs">
                <thead>
                  <tr className="text-left" style={{ color: 'var(--muted)' }}>
                    <th className="pl-4 py-3 w-8"><span className="sr-only">Status</span></th>
                    <th className="px-3 py-3 font-semibold">Problem</th>
                    <th className="px-3 py-3 font-semibold">Track</th>
                    <th className="px-3 py-3 font-semibold">Domain</th>
                    <th className="px-3 py-3 font-semibold">Difficulty</th>
                    <th className="px-3 py-3 font-semibold text-right">Best</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredProblems.map((p) => {
                    const prog = progressMap[p.slug];
                    return (
                      <tr
                        key={p.slug}
                      >
                        <td className="pl-4 py-3">
                          {prog?.status === 'solved' ? (
                            <CheckCircle2 size={16} role="img" aria-label="Solved" style={{ color: 'var(--ok)' }} />
                          ) : prog?.status === 'attempted' ? (
                            <CircleDot size={16} role="img" aria-label="Attempted" style={{ color: 'var(--warn)' }} />
                          ) : (
                            <Circle size={16} role="img" aria-label="Not started" style={{ color: 'var(--border)' }} />
                          )}
                        </td>
                        <th className="px-3 py-3 text-left font-normal">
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
                          <TrackChip track={p.track} />
                        </td>
                        <td className="px-3 py-3 whitespace-nowrap" style={{ color: 'var(--muted)' }}>{p.domain}</td>
                        <td className="px-3 py-3 whitespace-nowrap"><DifficultyChip difficulty={p.difficulty} /></td>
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
        </ErrorBoundary>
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
