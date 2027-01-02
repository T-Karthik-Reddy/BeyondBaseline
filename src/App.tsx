import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Bookmark,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Circle,
  CircleDot,
  Cloud,
  Code2,
  Compass,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  Medal,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Shuffle,
  Sun,
  Terminal,
  Trophy,
  X,
} from 'lucide-react';
import type {
  AppSettings,
  Difficulty,
  ExportBundle,
  GradeResult,
  Problem,
  ProblemProgress,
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
  loadDrillActivity,
  loadSettings,
  loadWorkspace,
  saveProgress,
  saveSettings,
  saveSubmission,
  saveWorkspace,
} from './services/storage';
import { pushProgressToGitHub } from './services/githubSync';
import { isSlug } from './services/validate';
import { PROBLEMS, formatContestDeadline, loadProblem, weeklyArena, weeklyRotation } from './services/problems';
import { ParetoScatterChart, type ParetoPoint } from './components/Charts';
import { CommandPalette, type PaletteRoute } from './components/CommandPalette';
import { DifficultyRing, SubmissionHeatmap } from './components/DashboardInstruments';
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
const PROBLEMS_PAGE_SIZE = 20;
const DIFF_RANK: Record<Difficulty, number> = { easy: 1, medium: 2, hard: 3, expert: 4 };
const VALID_TRACKS = new Set<Track>(TRACK_ORDER);
const VALID_DIFFS = new Set<Difficulty>(['easy', 'medium', 'hard', 'expert']);

type ViewMode =
  | 'dashboard'
  | 'problems'
  | 'curriculum'
  | 'arena'
  | 'competitions'
  | 'labs'
  | 'practice'
  | 'workspace';

type StatusFilter = 'all' | 'unsolved' | 'solved';
type SortKey = 'difficulty' | 'title' | 'track' | 'score';

interface ParsedRoute {
  view: ViewMode;
  slug: string | null;
  search?: string;
  track?: 'all' | Track;
  diff?: 'all' | Difficulty;
  status?: StatusFilter;
  bookmarked?: boolean;
  revision?: boolean;
  sort?: SortKey;
}

function parseHash(rawHash: string): ParsedRoute {
  const cleaned = rawHash.replace(/^#\/?/, '');
  const [pathPart, queryPart] = cleaned.split('?');
  if (pathPart.startsWith('problems/')) {
    const slug = pathPart.slice('problems/'.length);
    if (PROBLEMS.some((p) => p.slug === slug)) return { view: 'workspace', slug };
  }
  if (pathPart === 'problems') {
    const params = new URLSearchParams(queryPart || '');
    const t = params.get('track') as Track | null;
    const d = params.get('diff') as Difficulty | null;
    const st = params.get('status');
    const so = params.get('sort');
    return {
      view: 'problems',
      slug: null,
      search: params.get('q') ?? undefined,
      track: t && VALID_TRACKS.has(t) ? t : undefined,
      diff: d && VALID_DIFFS.has(d) ? d : undefined,
      status: st === 'unsolved' || st === 'solved' ? st : undefined,
      bookmarked: params.get('bookmarked') === '1' ? true : undefined,
      revision: params.get('revision') === '1' ? true : undefined,
      sort: so === 'difficulty' || so === 'title' || so === 'track' || so === 'score' ? so : undefined,
    };
  }
  if (
    pathPart === 'curriculum' ||
    pathPart === 'arena' ||
    pathPart === 'competitions' ||
    pathPart === 'labs' ||
    pathPart === 'practice' ||
    pathPart === 'dashboard'
  ) {
    return { view: pathPart, slug: null };
  }
  return { view: 'dashboard', slug: null };
}

function readInitialRoute(): ParsedRoute {
  if (typeof window === 'undefined') return { view: 'dashboard', slug: null };
  return parseHash(window.location.hash);
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (target.isContentEditable) return true;
  return false;
}

export function App() {
  const initialRoute = useMemo(() => readInitialRoute(), []);
  const [view, setView] = useState<ViewMode>(initialRoute.view);
  const [activeSlug, setActiveSlug] = useState<string | null>(initialRoute.slug);
  const [progressMap, setProgressMap] = useState<Record<string, ProblemProgress>>({});
  const [workspaces, setWorkspaces] = useState<Record<string, Record<string, string>>>({});
  const [submissions, setSubmissions] = useState<SubmissionRecord[]>([]);
  const [drillActivity, setDrillActivity] = useState(() => loadDrillActivity());
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [syncOpen, setSyncOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [railCollapsed, setRailCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem('bb-rail-collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [runtimeState, setRuntimeState] = useState<'idle' | 'ready'>('idle');
  const [boardEntries, setBoardEntries] = useState<
    { handle: string; slug: string; score: number; exportedAt: string }[]
  >(() => {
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
  const [osDark, setOsDark] = useState<boolean>(
    () => typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches
  );

  // Filters for Problem Browser (URL-synced)
  const [searchQuery, setSearchQuery] = useState(initialRoute.search ?? '');
  const [trackFilter, setTrackFilter] = useState<'all' | Track>(initialRoute.track ?? 'all');
  const [diffFilter, setDiffFilter] = useState<'all' | Difficulty>(initialRoute.diff ?? 'all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>(initialRoute.status ?? 'all');
  const [onlyBookmarked, setOnlyBookmarked] = useState(initialRoute.bookmarked ?? false);
  const [onlyRevision, setOnlyRevision] = useState(initialRoute.revision ?? false);
  const [sortKey, setSortKey] = useState<SortKey>(initialRoute.sort ?? 'difficulty');
  const [page, setPage] = useState(1);
  const [activeRowIdx, setActiveRowIdx] = useState(-1);
  const searchInputRef = useRef<HTMLInputElement>(null);

  // Persist rail collapsed state
  useEffect(() => {
    try {
      localStorage.setItem('bb-rail-collapsed', railCollapsed ? '1' : '0');
    } catch {
      // ignore storage errors
    }
  }, [railCollapsed]);

  // Load persisted IndexedDB data on startup
  useEffect(() => {
    Promise.all([loadAllProgress(), loadAllSubmissions(), loadSettings()]).then(([p, s, cfg]) => {
      setProgressMap(p);
      setSubmissions(s);
      setSettings(cfg);
      if (s.some((rec) => rec.source === 'pyodide')) {
        setRuntimeState('ready');
      }
    });
  }, []);

  // Keep streak and Practice Drills counts in sync when drills pass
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
    loadProblem(activeSlug)
      .then(async (p) => {
        const savedWorkspace = await loadWorkspace(activeSlug);
        if (!current) return;
        if (savedWorkspace) {
          setWorkspaces((prev) => (prev[activeSlug] ? prev : { ...prev, [activeSlug]: savedWorkspace }));
        }
        setActiveProblem(p);
      })
      .catch(
        () =>
          current &&
          setLoadError('This problem could not be loaded. Check your connection and try again.')
      );
    return () => {
      current = false;
    };
  }, [activeSlug]);

  const weekly = useMemo(() => weeklyArena(), []);
  const rotating = useMemo(() => weeklyRotation(), []);
  const [weeklyArenaDetail, setWeeklyArenaDetail] = useState<Problem | null>(null);

  useEffect(() => {
    if (!weekly.problem?.slug) return;
    let current = true;
    loadProblem(weekly.problem.slug)
      .then((p) => {
        if (current) setWeeklyArenaDetail(p);
      })
      .catch(() => {
        if (current) setWeeklyArenaDetail(null);
      });
    return () => {
      current = false;
    };
  }, [weekly.problem?.slug]);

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

  const activityEntries = useMemo(
    () => [...submissions, ...drillActivity.passedDates],
    [submissions, drillActivity.passedDates]
  );

  const streak = useMemo(() => computeStreak(activityEntries), [activityEntries]);

  const trackStats = useMemo(() => {
    return TRACK_ORDER.map((t) => {
      const list = PROBLEMS.filter((p) => p.track === t);
      const solved = list.filter((p) => progressMap[p.slug]?.status === 'solved').length;
      return { track: t, solved, total: list.length };
    });
  }, [progressMap]);

  const difficultyCounts = useMemo(() => {
    const counts: Record<Difficulty, number> = { easy: 0, medium: 0, hard: 0, expert: 0 };
    for (const p of PROBLEMS) counts[p.difficulty] += 1;
    return counts;
  }, []);

  const domainStats = useMemo(() => {
    const map = new Map<string, { domain: string; solved: number; total: number; avgBest: number }>();
    for (const p of PROBLEMS) {
      const cur = map.get(p.domain) ?? { domain: p.domain, solved: 0, total: 0, avgBest: 0 };
      cur.total += 1;
      if (progressMap[p.slug]?.status === 'solved') cur.solved += 1;
      cur.avgBest += progressMap[p.slug]?.bestScore || 0;
      map.set(p.domain, cur);
    }
    return Array.from(map.values()).map((d) => ({
      ...d,
      avgBest: d.avgBest / Math.max(1, d.total),
    }));
  }, [progressMap]);

  const weakDomains = useMemo(() => {
    return domainStats
      .filter((d) => d.solved < d.total)
      .sort((a, b) => a.solved / a.total - b.solved / b.total || a.avgBest - b.avgBest || b.total - a.total)
      .slice(0, 3);
  }, [domainStats]);

  const weakestDomain = weakDomains[0]?.domain ?? '';

  const nextProblem = useMemo(() => {
    if (submissions.length === 0 && solvedCount === 0) {
      return PROBLEMS.find((p) => p.slug === 'gym-linear-regression') || PROBLEMS[0];
    }
    return (
      PROBLEMS.find((p) => p.domain === weakestDomain && progressMap[p.slug]?.status !== 'solved') ||
      PROBLEMS.find((p) => progressMap[p.slug]?.status !== 'solved' && p.track === 'gym') ||
      PROBLEMS.find((p) => progressMap[p.slug]?.status !== 'solved') ||
      PROBLEMS[0]
    );
  }, [progressMap, weakestDomain, submissions.length, solvedCount]);

  // Real problem index lookup for # column and prev/next workspace awareness
  const problemIndexMap = useMemo(() => {
    const m = new Map<string, number>();
    PROBLEMS.forEach((p, idx) => m.set(p.slug, idx + 1));
    return m;
  }, []);

  const arenaProblems = useMemo(() => PROBLEMS.filter((p) => p.track === 'arena'), []);
  const drillsSolvedCount = useMemo(
    () => Math.min(TOTAL_PRACTICE_DRILLS, drillActivity.pythonPassed + drillActivity.sqlPassed),
    [drillActivity.pythonPassed, drillActivity.sqlPassed]
  );

  // Weekly Arena Pareto chart points: ONLY real references from problem config + real user submissions
  const weeklyParetoPoints = useMemo<ParetoPoint[]>(() => {
    const cfg = weeklyArenaDetail?.pareto_config;
    if (!cfg || !weekly.problem) return [];
    const pts: ParetoPoint[] = [];
    const userSubs = submissions.filter((s) => s.problemSlug === weekly.problem!.slug);
    for (const s of userSubs.slice(0, 12)) {
      const rawX = Number(s.metrics?.[cfg.xKey]);
      const rawY = Number(s.metrics?.[cfg.yKey]);
      if (Number.isFinite(rawX) && Number.isFinite(rawY)) {
        const isGold = rawY >= cfg.goldYMin && rawX <= cfg.goldXMax;
        pts.push({
          id: s.id,
          label: `Run ${s.score}`,
          x: rawX,
          y: rawY,
          tier: isGold ? 'gold' : s.status === 'passed' ? 'pass' : 'baseline',
          isUser: true,
        });
      }
    }
    return pts;
  }, [weeklyArenaDetail, weekly.problem, submissions]);

  const weeklyHasUserRuns = weeklyParetoPoints.length > 0;

  const filteredProblems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const nowIso = new Date().toISOString();
    const list = PROBLEMS.filter((p) => {
      if (trackFilter !== 'all' && p.track !== trackFilter) return false;
      if (diffFilter !== 'all' && p.difficulty !== diffFilter) return false;
      const prog = progressMap[p.slug];
      if (statusFilter === 'solved' && prog?.status !== 'solved') return false;
      if (statusFilter === 'unsolved' && prog?.status === 'solved') return false;
      if (onlyBookmarked && !prog?.bookmarked) return false;
      if (onlyRevision) {
        const rev = prog?.nextReviewAt;
        if (!rev || rev > nowIso) return false;
      }
      if (q) {
        const hay = `${p.title} ${p.slug} ${p.domain} ${p.summary} ${p.tags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    return [...list].sort((a, b) => {
      if (sortKey === 'title') return a.title.localeCompare(b.title);
      if (sortKey === 'track') return a.track.localeCompare(b.track) || a.title.localeCompare(b.title);
      if (sortKey === 'score') {
        return (progressMap[b.slug]?.bestScore || 0) - (progressMap[a.slug]?.bestScore || 0) || a.title.localeCompare(b.title);
      }
      return DIFF_RANK[a.difficulty] - DIFF_RANK[b.difficulty] || a.title.localeCompare(b.title);
    });
  }, [searchQuery, trackFilter, diffFilter, statusFilter, onlyBookmarked, onlyRevision, sortKey, progressMap]);

  const totalPages = Math.max(1, Math.ceil(filteredProblems.length / PROBLEMS_PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pagedProblems = useMemo(
    () => filteredProblems.slice((safePage - 1) * PROBLEMS_PAGE_SIZE, safePage * PROBLEMS_PAGE_SIZE),
    [filteredProblems, safePage]
  );

  // Reset pagination & row focus when filters change
  useEffect(() => {
    setPage(1);
    setActiveRowIdx(-1);
  }, [searchQuery, trackFilter, diffFilter, statusFilter, onlyBookmarked, onlyRevision, sortKey]);

  useEffect(() => {
    setActiveRowIdx((prev) => (pagedProblems.length === 0 ? 0 : Math.min(prev, pagedProblems.length - 1)));
  }, [pagedProblems.length]);

  const openProblem = (slug: string) => {
    setActiveSlug(slug);
    setView('workspace');
    setRailCollapsed(true);
    setMobileNavOpen(false);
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
    const next: ProblemProgress = {
      ...prev,
      ...patch,
      updatedAt: patch.updatedAt ?? new Date().toISOString(),
    };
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
    if (res.source === 'pyodide') setRuntimeState('ready');
    const now = new Date();
    const nowIso = now.toISOString();
    const prev = progressMap[problem.slug];
    const alreadySolved = prev?.status === 'solved';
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

  // Hash routing (keeps #/problems intact + optional query string for filters)
  useEffect(() => {
    const applyHash = () => {
      const parsed = parseHash(window.location.hash);
      if (parsed.view === 'workspace' && parsed.slug) {
        setActiveSlug(parsed.slug);
        setView('workspace');
        return;
      }
      setView(parsed.view);
      if (parsed.view === 'problems') {
        if (parsed.search !== undefined) setSearchQuery(parsed.search);
        if (parsed.track !== undefined) setTrackFilter(parsed.track);
        if (parsed.diff !== undefined) setDiffFilter(parsed.diff);
        if (parsed.status !== undefined) setStatusFilter(parsed.status);
        if (parsed.bookmarked !== undefined) setOnlyBookmarked(parsed.bookmarked);
        if (parsed.revision !== undefined) setOnlyRevision(parsed.revision);
        if (parsed.sort !== undefined) setSortKey(parsed.sort);
      }
    };
    window.addEventListener('hashchange', applyHash);
    return () => window.removeEventListener('hashchange', applyHash);
  }, []);

  useEffect(() => {
    let nextHash = `#/${view}`;
    if (view === 'workspace' && activeSlug) {
      nextHash = `#/problems/${activeSlug}`;
    } else if (view === 'problems') {
      const params = new URLSearchParams();
      if (searchQuery.trim()) params.set('q', searchQuery.trim());
      if (trackFilter !== 'all') params.set('track', trackFilter);
      if (diffFilter !== 'all') params.set('diff', diffFilter);
      if (statusFilter !== 'all') params.set('status', statusFilter);
      if (onlyBookmarked) params.set('bookmarked', '1');
      if (onlyRevision) params.set('revision', '1');
      if (sortKey !== 'difficulty') params.set('sort', sortKey);
      const qs = params.toString();
      nextHash = qs ? `#/problems?${qs}` : '#/problems';
    }
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash);
    }
    const pageLabel =
      view === 'workspace' && activeSummary
        ? `${activeSummary.title} — BeyondBaseline`
        : `${view.charAt(0).toUpperCase()}${view.slice(1)} — BeyondBaseline`;
    document.title = pageLabel;
  }, [
    view,
    activeSlug,
    activeSummary,
    searchQuery,
    trackFilter,
    diffFilter,
    statusFilter,
    onlyBookmarked,
    onlyRevision,
    sortKey,
  ]);

  // Global keyboard shortcuts: Cmd/Ctrl+K palette, [ rail toggle, Problems j/k/Enter//
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }
      if (paletteOpen || syncOpen) return;
      if (isEditableElement(e.target)) return;

      if (e.key === '[' && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        setRailCollapsed((prev) => !prev);
        return;
      }

      if (view === 'problems') {
        if (e.key === '/') {
          e.preventDefault();
          searchInputRef.current?.focus();
          return;
        }
        if (e.key === 'j') {
          e.preventDefault();
          setActiveRowIdx((prev) =>
            pagedProblems.length === 0 ? -1 : prev < 0 ? 0 : Math.min(pagedProblems.length - 1, prev + 1)
          );
          return;
        }
        if (e.key === 'k') {
          e.preventDefault();
          setActiveRowIdx((prev) => Math.max(0, prev - 1));
          return;
        }
        if (e.key === 'Enter' && pagedProblems[activeRowIdx]) {
          e.preventDefault();
          openProblem(pagedProblems[activeRowIdx].slug);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [paletteOpen, syncOpen, view, pagedProblems, activeRowIdx]);

  const cycleTheme = () => {
    const nextTheme = isDark ? 'light' : 'dark';
    void handleSaveSettings({ ...settings, theme: nextTheme });
  };

  const navItems: {
    key: PaletteRoute;
    label: string;
    icon: React.ReactNode;
    count?: string;
  }[] = [
    {
      key: 'dashboard',
      label: 'Dashboard',
      icon: <LayoutDashboard size={15} />,
      count: `${solvedCount}/${PROBLEMS.length}`,
    },
    {
      key: 'problems',
      label: 'Problems',
      icon: <Code2 size={15} />,
      count: `${PROBLEMS.length}`,
    },
    {
      key: 'curriculum',
      label: 'Curriculum',
      icon: <Compass size={15} />,
      count: '10',
    },
    {
      key: 'arena',
      label: 'Arena',
      icon: <Trophy size={15} />,
      count: `${arenaProblems.length}`,
    },
    {
      key: 'competitions',
      label: 'Competitions',
      icon: <Medal size={15} />,
      count: rotating.problem ? '1' : '0',
    },
    {
      key: 'labs',
      label: 'Labs',
      icon: <FlaskConical size={15} />,
    },
    {
      key: 'practice',
      label: 'Practice',
      icon: <Terminal size={15} />,
      count: `${drillsSolvedCount}/${TOTAL_PRACTICE_DRILLS} drills`,
    },
  ];

  const isNavActive = (key: PaletteRoute) =>
    view === key ||
    (view === 'workspace' &&
      ((activeSummary?.track === 'arena' && key === 'arena') ||
        (activeSummary?.track !== 'arena' && key === 'problems')));

  const syncLabel =
    settings.github.token && settings.github.lastSyncedAt
      ? 'Synced'
      : settings.github.token
      ? 'Not Synced Yet'
      : 'GitHub Sync';

  const syncStyle: React.CSSProperties = {
    background:
      settings.github.token && settings.github.lastSyncedAt
        ? 'var(--ok-bg)'
        : settings.github.token
        ? 'var(--warn-bg)'
        : 'var(--surface)',
    borderColor:
      settings.github.token && settings.github.lastSyncedAt
        ? 'var(--ok)'
        : settings.github.token
        ? 'var(--warn)'
        : 'var(--border)',
    color:
      settings.github.token && settings.github.lastSyncedAt
        ? 'var(--ok)'
        : settings.github.token
        ? 'var(--warn)'
        : 'var(--text-2)',
  };

  const resetFilters = () => {
    setSearchQuery('');
    setTrackFilter('all');
    setDiffFilter('all');
    setStatusFilter('all');
    setOnlyBookmarked(false);
    setOnlyRevision(false);
    setSortKey('difficulty');
  };

  return (
    <div className="min-h-screen flex" style={{ background: 'var(--bg)', color: 'var(--text)' }}>
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-3 focus:py-2 focus:rounded-[4px] focus:text-xs focus:font-semibold"
        style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
      >
        Skip to content
      </a>

      {/* Desktop Left Rail */}
      <aside
        className="hidden md:flex flex-col shrink-0 bb-rail sticky top-0 h-screen"
        style={{ width: railCollapsed ? 56 : 220 }}
      >
        {/* Brand row */}
        <div
          className="h-12 flex items-center gap-2 px-3 border-b shrink-0"
          style={{ borderColor: 'var(--border)' }}
        >
          <button
            type="button"
            onClick={() => setView('dashboard')}
            className="flex items-center gap-2 font-semibold text-[14px] tracking-tight cursor-pointer min-w-0"
            title="BeyondBaseline"
          >
            <img src="./favicon.svg" alt="" className="w-5 h-5 rounded-[3px] shrink-0" />
            {!railCollapsed && <span className="truncate">BeyondBaseline</span>}
          </button>
        </div>

        {/* Primary nav */}
        <nav aria-label="Primary navigation" className="p-2 flex flex-col gap-0.5 shrink-0">
          {navItems.map((item) => {
            const active = isNavActive(item.key);
            return (
              <button
                key={item.key}
                type="button"
                aria-current={active ? 'page' : undefined}
                title={railCollapsed ? item.label : undefined}
                onClick={() => setView(item.key)}
                className="bb-rail-item"
                style={railCollapsed ? { justifyContent: 'center', padding: '0 6px' } : undefined}
              >
                <span className="bb-rail-dot" />
                <span className="shrink-0" style={{ color: active ? 'var(--accent)' : 'var(--muted)' }}>
                  {item.icon}
                </span>
                {!railCollapsed && (
                  <>
                    <span className="flex-1 text-left truncate">{item.label}</span>
                    {item.count !== undefined && (
                      <span className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                        {item.count}
                      </span>
                    )}
                  </>
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom expanded rail instruments */}
        {!railCollapsed && (
          <div className="mt-auto p-3 space-y-3 border-t overflow-y-auto" style={{ borderColor: 'var(--border)' }}>
            {/* Continue / Get Started card */}
            {nextProblem && (
              <div className="bb-card p-2.5 space-y-2" style={{ background: 'var(--surface-2)' }}>
                <div className="bb-micro">{submissions.length > 0 || solvedCount > 0 ? 'Continue' : 'Get started'}</div>
                <div className="text-xs font-semibold leading-snug line-clamp-2">
                  {submissions.length > 0 || solvedCount > 0
                    ? nextProblem.title
                    : (PROBLEMS.find((p) => p.slug === 'gym-linear-regression')?.title || nextProblem.title)}
                </div>
                <button
                  type="button"
                  onClick={() =>
                    openProblem(
                      submissions.length > 0 || solvedCount > 0
                        ? nextProblem.slug
                        : (PROBLEMS.find((p) => p.slug === 'gym-linear-regression')?.slug || nextProblem.slug)
                    )
                  }
                  className="bb-btn bb-btn-ink w-full text-xs"
                  style={{ minHeight: 28, padding: '0 8px' }}
                >
                  {submissions.length > 0 || solvedCount > 0 ? 'Open Workspace' : 'Start first problem'} <ArrowRight size={12} />
                </button>
              </div>
            )}

            {/* Due reviews */}
            <button
              type="button"
              onClick={() => {
                setOnlyRevision(true);
                setView('problems');
              }}
              className="w-full flex items-center justify-between text-xs px-1 py-1 cursor-pointer hover:underline"
              style={{ color: revisionDueCount > 0 ? 'var(--warn)' : 'var(--text-2)' }}
            >
              <span className="bb-micro" style={{ color: revisionDueCount > 0 ? 'var(--warn)' : 'var(--muted)' }}>
                Due reviews
              </span>
              <span className="font-mono font-semibold tabular-nums">{revisionDueCount}</span>
            </button>

            {/* Weak domains — hidden until the learner has recorded activity */}
            {(submissions.length > 0 || solvedCount > 0) && weakDomains.length > 0 && (
              <div className="space-y-1.5 px-1">
                <div className="bb-micro">Weak domains</div>
                {weakDomains.map((d) => (
                  <button
                    key={d.domain}
                    type="button"
                    onClick={() => {
                      resetFilters();
                      setSearchQuery(d.domain);
                      setView('problems');
                    }}
                    className="w-full flex items-center justify-between gap-2 text-xs text-left cursor-pointer hover:underline"
                  >
                    <span className="truncate" style={{ color: 'var(--text-2)' }}>
                      {d.domain}
                    </span>
                    <span className="font-mono tabular-nums shrink-0" style={{ color: 'var(--muted)' }}>
                      {d.solved}/{d.total}
                    </span>
                  </button>
                ))}
              </div>
            )}

            {/* Sync + Runtime status */}
            <div className="pt-2 border-t space-y-2" style={{ borderColor: 'var(--border)' }}>
              <button
                type="button"
                onClick={() => setSyncOpen(true)}
                className="bb-btn w-full text-xs justify-start"
                style={{ ...syncStyle, minHeight: 28, padding: '0 8px' }}
              >
                {settings.github.token ? <GitBranch size={13} /> : <Cloud size={13} />}
                <span className="truncate">{syncLabel}</span>
              </button>
              <div className="flex items-center gap-2 px-1 text-xs" style={{ color: 'var(--muted)' }}>
                <span
                  className="w-2 h-2 rounded-[1px] shrink-0"
                  style={{ background: runtimeState === 'ready' ? 'var(--ok)' : 'var(--border-strong)' }}
                />
                <span className="font-mono truncate">
                  Browser Python · {runtimeState === 'ready' ? 'Ready' : 'Idle'}
                </span>
              </div>
            </div>
          </div>
        )}
      </aside>

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Minimal Top Bar */}
        <header
          className="sticky top-0 z-20 h-12 border-b px-3 sm:px-4 flex items-center justify-between gap-3 shrink-0"
          style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <button
              type="button"
              className="md:hidden bb-btn"
              style={{ minHeight: 30, padding: '0 8px' }}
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
              className="md:hidden flex items-center gap-2 font-semibold text-[14px] tracking-tight cursor-pointer shrink-0"
            >
              <img src="./favicon.svg" alt="" className="w-5 h-5 rounded-[3px]" />
              <span>BeyondBaseline</span>
            </button>

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="hidden md:flex items-center gap-2.5 h-8 px-3 border rounded-[4px] w-full max-w-[400px] text-xs cursor-pointer"
              style={{
                background: 'var(--surface-2)',
                borderColor: 'var(--border)',
                color: 'var(--muted)',
              }}
              aria-label="Open command palette"
            >
              <Search size={13} className="shrink-0" />
              <span className="flex-1 text-left truncate">Search problems, tracks, actions...</span>
              <kbd
                className="font-mono text-xs px-1.5 py-0.5 border rounded-[3px] shrink-0 leading-none"
                style={{ borderColor: 'var(--border)', background: 'var(--surface)', color: 'var(--muted)' }}
              >
                ⌘K
              </kbd>
            </button>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="md:hidden bb-btn"
              style={{ minHeight: 30, padding: '0 8px' }}
              aria-label="Search"
            >
              <Search size={14} />
            </button>
            <button
              type="button"
              onClick={() => setSyncOpen(true)}
              className="md:hidden bb-btn text-xs"
              style={{ ...syncStyle, minHeight: 30, padding: '0 10px' }}
              title={
                settings.github.lastSyncedAt
                  ? `Last synced: ${new Date(settings.github.lastSyncedAt).toLocaleString()}`
                  : settings.github.token
                  ? 'Token saved — not synced yet'
                  : 'Configure BYO-GitHub Progress Sync & local settings'
              }
            >
              {settings.github.token ? <GitBranch size={13} /> : <Cloud size={13} />}
              <span className="hidden sm:inline">{syncLabel}</span>
            </button>
            <button
              type="button"
              onClick={cycleTheme}
              className="bb-btn"
              style={{ minHeight: 30, padding: '0 8px' }}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {isDark ? <Sun size={14} /> : <Moon size={14} />}
            </button>
            <button
              type="button"
              onClick={() => setRailCollapsed((c) => !c)}
              className="hidden md:inline-flex bb-btn"
              style={{ minHeight: 30, padding: '0 8px' }}
              aria-label={railCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              title={railCollapsed ? 'Expand sidebar ([)' : 'Collapse sidebar ([)'}
            >
              {railCollapsed ? <PanelLeftOpen size={14} /> : <PanelLeftClose size={14} />}
            </button>
          </div>
        </header>

        {/* Mobile 7-route vertical sheet */}
        {mobileNavOpen && (
          <nav
            className="md:hidden border-b px-3 py-2 flex flex-col gap-1 sticky top-12 z-20"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            aria-label="Mobile navigation"
          >
            {navItems.map((item) => {
              const active = isNavActive(item.key);
              return (
                <button
                  key={item.key}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => {
                    setView(item.key);
                    setMobileNavOpen(false);
                  }}
                  className="bb-rail-item"
                >
                  <span className="bb-rail-dot" />
                  <span style={{ color: active ? 'var(--accent)' : 'var(--muted)' }}>{item.icon}</span>
                  <span className="flex-1 text-left">{item.label}</span>
                  {item.count !== undefined && (
                    <span className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                      {item.count}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        )}

        {/* Main Content */}
        <main id="main-content" className="flex-1 min-w-0">
          <ErrorBoundary>
            {view === 'workspace' && !activeProblem ? (
              <p
                className="p-6 text-sm"
                role="status"
                style={{ color: loadError ? 'var(--danger)' : 'var(--muted)' }}
              >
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
                    hasPrev={PROBLEMS.findIndex((p) => p.slug === activeProblem.slug) > 0}
                    hasNext={PROBLEMS.findIndex((p) => p.slug === activeProblem.slug) < PROBLEMS.length - 1}
                    onPrevProblem={() => {
                      const idx = PROBLEMS.findIndex((p) => p.slug === activeProblem.slug);
                      if (idx > 0) openProblem(PROBLEMS[idx - 1].slug);
                    }}
                    onNextProblem={() => {
                      const idx = PROBLEMS.findIndex((p) => p.slug === activeProblem.slug);
                      if (idx >= 0 && idx < PROBLEMS.length - 1) openProblem(PROBLEMS[idx + 1].slug);
                    }}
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
              <div className="max-w-[1360px] mx-auto px-4 sm:px-6 py-6 space-y-6">
                {/* Clean header row — NO hero */}
                <header className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b" style={{ borderColor: 'var(--border)' }}>
                  <div className="space-y-1">
                    <h1 className="text-[28px] font-semibold tracking-[-0.5px] leading-[34px]">
                      Dashboard
                    </h1>
                    <p className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                      {PROBLEMS.length} problems · {TRACK_ORDER.length} tracks · {solvedCount} solved · {streak}d streak · {submissions.length} runs
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button type="button" onClick={openRandom} className="bb-btn">
                      <Shuffle size={14} /> Random problem
                    </button>
                    {nextProblem && (
                      <button
                        type="button"
                        onClick={() => openProblem(nextProblem.slug)}
                        className="bb-btn bb-btn-primary shrink-0"
                        title={nextProblem.title}
                      >
                        <span>
                          {submissions.length > 0 || solvedCount > 0 ? 'Continue' : 'Start first problem'}
                        </span>
                        <ArrowRight size={14} className="shrink-0" />
                      </button>
                    )}
                  </div>
                </header>

                {/* 2-column instruments row */}
                <section className="grid grid-cols-1 lg:grid-cols-12 gap-4" aria-label="Progress instruments">
                  <div className="lg:col-span-5">
                    <DifficultyRing problems={PROBLEMS} progressMap={progressMap} />
                  </div>
                  <div className="lg:col-span-7">
                    <SubmissionHeatmap entries={activityEntries} weeks={52} />
                  </div>
                </section>

                {/* Tracks flat table */}
                <section className="bb-card overflow-hidden" aria-label="Tracks">
                  <div className="px-4 py-3 border-b flex items-center justify-between" style={{ borderColor: 'var(--border)' }}>
                    <h2 className="text-[14px] font-semibold">Tracks</h2>
                    <span className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                      {solvedCount} / {PROBLEMS.length} total
                    </span>
                  </div>
                  <div className="bb-table-wrap">
                    <table className="bb-table">
                      <thead>
                        <tr>
                          <th>Track</th>
                          <th>Focus</th>
                          <th style={{ width: 220 }}>Progress</th>
                          <th style={{ textAlign: 'right', width: 100 }}>Solved</th>
                        </tr>
                      </thead>
                      <tbody>
                        {trackStats.map((t) => {
                          const pct = t.total > 0 ? Math.round((t.solved / t.total) * 100) : 0;
                          return (
                            <tr
                              key={t.track}
                              className="cursor-pointer"
                              style={trackColor(t.track)}
                              onClick={() => {
                                resetFilters();
                                setTrackFilter(t.track);
                                setView('problems');
                              }}
                            >
                              <td className="whitespace-nowrap">
                                <div className="flex items-center gap-2 font-medium">
                                  <span style={{ color: 'var(--tc)' }}>{TRACKS[t.track].icon}</span>
                                  <span>{TRACKS[t.track].label}</span>
                                </div>
                              </td>
                              <td style={{ color: 'var(--text-2)' }}>{TRACKS[t.track].blurb}</td>
                              <td>
                                <div className="flex items-center gap-2.5">
                                  <div
                                    className="h-[4px] flex-1 rounded-[1px] overflow-hidden"
                                    style={{ background: 'var(--surface-2)' }}
                                  >
                                    <div
                                      className="h-full"
                                      style={{ width: `${pct}%`, background: 'var(--tc)' }}
                                    />
                                  </div>
                                  <span className="font-mono text-xs tabular-nums w-9 text-right" style={{ color: 'var(--muted)' }}>
                                    {pct}%
                                  </span>
                                </div>
                              </td>
                              <td className="font-mono text-xs tabular-nums text-right">
                                {t.solved} / {t.total}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </section>

                {/* Weekly Arena + Recent Submissions */}
                <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                  <div className="bb-card lg:col-span-7 p-5 space-y-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1 min-w-0">
                        <div className="bb-micro">Weekly Arena</div>
                        <h2 className="text-[16px] font-semibold leading-snug">
                          {weekly.problem ? weekly.problem.title : 'No active Arena contest'}
                        </h2>
                        <p className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                          Ends {formatContestDeadline(weekly.endsAt)} · Local:{' '}
                          {weekly.endsAt.toLocaleString(undefined, {
                            weekday: 'short',
                            day: '2-digit',
                            month: 'short',
                            hour: '2-digit',
                            minute: '2-digit',
                          })}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => (weekly.problem ? openProblem(weekly.problem.slug) : setView('arena'))}
                        className="bb-btn shrink-0"
                      >
                        Open Arena <ArrowRight size={13} />
                      </button>
                    </div>

                    {weeklyArenaDetail?.pareto_config ? (
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums" style={{ color: 'var(--text-2)' }}>
                          <span>
                            Gold target: {weeklyArenaDetail.pareto_config.yLabel} ≥{' '}
                            {weeklyArenaDetail.pareto_config.goldYMin} and{' '}
                            {weeklyArenaDetail.pareto_config.xLabel} ≤{' '}
                            {weeklyArenaDetail.pareto_config.goldXMax}
                          </span>
                          <span style={{ color: 'var(--muted)' }}>
                            {weeklyHasUserRuns
                              ? `${weeklyParetoPoints.length} local run${weeklyParetoPoints.length === 1 ? '' : 's'}`
                              : '0 local runs yet'}
                          </span>
                        </div>
                        <div
                          className="border rounded-[4px] p-2 relative"
                          style={{ borderColor: 'var(--border)', background: 'var(--bg)' }}
                        >
                          <ParetoScatterChart
                            points={weeklyParetoPoints}
                            config={weeklyArenaDetail.pareto_config}
                          />
                          {!weeklyHasUserRuns && (
                            <p
                              className="text-xs text-center pt-1 pb-2"
                              style={{ color: 'var(--muted)' }}
                            >
                              No local Arena runs recorded for this challenge yet. Submit a solution in the workspace to plot your Pareto points.
                            </p>
                          )}
                        </div>
                      </div>
                    ) : (
                      <div
                        className="border rounded-[4px] p-6 text-xs"
                        style={{ borderColor: 'var(--border)', color: 'var(--muted)' }}
                      >
                        Pareto frontier specification is loading for the weekly Arena challenge.
                      </div>
                    )}
                  </div>

                  <div className="bb-card lg:col-span-5 p-5 flex flex-col gap-3">
                    <div className="flex items-center justify-between">
                      <h2 className="text-[14px] font-semibold">Recent submissions</h2>
                      <span className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                        {submissions.length} total
                      </span>
                    </div>

                    {submissions.length === 0 ? (
                      <div
                        className="border rounded-[4px] p-5 text-xs"
                        style={{ borderColor: 'var(--border)', color: 'var(--muted)' }}
                      >
                        No local submissions yet. Run your first check to see attempt history here.
                      </div>
                    ) : (
                      <ul className="divide-y border-t border-b" style={{ borderColor: 'var(--border)' }}>
                        {submissions.slice(0, 6).map((s) => (
                          <li key={s.id} className="py-2.5 flex items-center justify-between gap-3">
                            <button
                              type="button"
                              onClick={() => openProblem(s.problemSlug)}
                              className="text-left min-w-0 cursor-pointer flex-1"
                            >
                              <div className="text-[13px] font-medium truncate hover:underline">
                                {PROBLEMS.find((pr) => pr.slug === s.problemSlug)?.title || s.problemSlug}
                              </div>
                              <div className="text-xs truncate" style={{ color: 'var(--muted)' }}>
                                {s.summary}
                              </div>
                            </button>
                            <span
                              className="font-mono text-xs font-semibold tabular-nums shrink-0"
                              style={{ color: s.status === 'passed' ? 'var(--ok)' : 'var(--danger)' }}
                            >
                              {s.score}/100
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}

                    <div className="mt-auto pt-2 text-xs" style={{ color: 'var(--muted)' }}>
                      Local-only storage in IndexedDB. Optional backup via{' '}
                      <button
                        type="button"
                        onClick={() => setSyncOpen(true)}
                        className="underline cursor-pointer"
                        style={{ color: 'var(--text-2)' }}
                      >
                        your own GitHub
                      </button>
                      .
                    </div>
                  </div>
                </section>
              </div>
            ) : view === 'competitions' ? (
              <div className="max-w-[1360px] mx-auto px-4 sm:px-6 py-6 space-y-5">
                <header className="pb-4 border-b flex flex-wrap items-end justify-between gap-3" style={{ borderColor: 'var(--border)' }}>
                  <div className="space-y-1">
                    <h1 className="text-[28px] font-semibold tracking-[-0.5px] leading-[34px] flex items-center gap-2.5">
                      <Medal size={22} style={{ color: 'var(--accent)' }} /> Competitions
                    </h1>
                    <p className="text-xs" style={{ color: 'var(--muted)' }}>
                      Weekly local challenge rotation — runs entirely in your browser.
                    </p>
                  </div>
                </header>

                {rotating.problem ? (
                  <div className="space-y-4">
                    <div className="bb-card p-6 space-y-4">
                      <div className="flex flex-wrap items-start justify-between gap-4">
                        <div className="space-y-1.5 min-w-0">
                          <div className="bb-micro" style={{ color: 'var(--accent)' }}>
                            This week · {rotating.modeLabel}
                          </div>
                          <h2 className="text-[20px] font-semibold tracking-[-0.3px]">
                            {rotating.problem.title}
                          </h2>
                          <p className="text-[13px] max-w-2xl" style={{ color: 'var(--text-2)' }}>
                            {rotating.problem.summary}
                          </p>
                          <p className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                            Ends {formatContestDeadline(rotating.endsAt)}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => openProblem(rotating.problem!.slug)}
                          className="bb-btn bb-btn-primary shrink-0"
                        >
                          Open Weekly Challenge <ArrowRight size={14} />
                        </button>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="bb-card p-4 space-y-2 text-xs">
                        <div className="bb-micro">Format &amp; rules</div>
                        <ul className="space-y-1.5 list-disc pl-4" style={{ color: 'var(--text-2)' }}>
                          <li>Rotates automatically every week (same schedule worldwide).</li>
                          <li>Runs locally in your browser with deterministic grading checks.</li>
                          <li>No server ranking — compare against your own best runs or export JSON in Arena.</li>
                        </ul>
                      </div>
                      <div className="bb-card p-4 space-y-2 text-xs">
                        <div className="bb-micro">Your attempts on this challenge</div>
                        {(() => {
                          const mine = submissions.filter((s) => s.problemSlug === rotating.problem!.slug);
                          if (mine.length === 0) {
                            return (
                              <p style={{ color: 'var(--muted)' }}>
                                No attempts recorded for {rotating.problem.title} yet.
                              </p>
                            );
                          }
                          return (
                            <ul className="space-y-1 font-mono tabular-nums">
                              {mine.slice(0, 5).map((s) => (
                                <li key={s.id} className="flex items-center justify-between">
                                  <span style={{ color: s.status === 'passed' ? 'var(--ok)' : 'var(--danger)' }}>
                                    {s.status.toUpperCase()} · {s.score}/100
                                  </span>
                                  <span style={{ color: 'var(--muted)' }}>
                                    {new Date(s.timestamp).toLocaleDateString()}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          );
                        })()}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="bb-card px-6 py-16 text-center text-xs" style={{ color: 'var(--muted)' }}>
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
                    resetFilters();
                    setSearchQuery(domain);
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
              <div className="max-w-[1360px] mx-auto px-4 sm:px-6 py-6 space-y-5">
                <header className="pb-4 border-b flex flex-wrap items-end justify-between gap-4" style={{ borderColor: 'var(--border)' }}>
                  <div className="space-y-1">
                    <h1 className="text-[28px] font-semibold tracking-[-0.5px] leading-[34px] flex items-center gap-2.5">
                      <Trophy size={22} style={{ color: 'var(--accent)' }} /> Pareto Arena
                    </h1>
                    <p className="text-[13px] max-w-2xl" style={{ color: 'var(--muted)' }}>
                      AI-allowed multi-objective optimization contests. Push past the baseline along accuracy, latency ratio, and serialized model size simultaneously.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        const arenaScores = arenaProblems.map((p) => ({
                          handle: settings.github.owner || 'local-learner',
                          slug: p.slug,
                          score: progressMap[p.slug]?.bestScore || 0,
                          exportedAt: new Date().toISOString(),
                        }));
                        const blob = new Blob(
                          [JSON.stringify({ schema: 'bb-leaderboard-v1', entries: arenaScores }, null, 2)],
                          { type: 'application/json' }
                        );
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = 'beyondbaseline-arena-receipt.json';
                        a.click();
                        URL.revokeObjectURL(url);
                      }}
                      disabled={!arenaProblems.some((p) => (progressMap[p.slug]?.bestScore || 0) > 0)}
                      title={!arenaProblems.some((p) => (progressMap[p.slug]?.bestScore || 0) > 0) ? 'Complete an Arena run first to export' : 'Export your local Arena run JSON'}
                      className="bb-btn text-xs"
                    >
                      Export Arena Receipt JSON
                    </button>
                    <label className="bb-btn text-xs cursor-pointer">
                      Import Saved Runs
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
                                parsed &&
                                typeof parsed === 'object' &&
                                Array.isArray((parsed as Record<string, unknown>).entries)
                                  ? ((parsed as Record<string, unknown>).entries as unknown[])
                                  : [];
                              const clean = rawEntries
                                .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
                                .filter(
                                  (x) =>
                                    typeof x.handle === 'string' &&
                                    isSlug(x.slug) &&
                                    typeof x.score === 'number' &&
                                    Number.isFinite(x.score)
                                )
                                .map((x) => ({
                                  handle: String(x.handle).slice(0, 40),
                                  slug: String(x.slug),
                                  score: Math.min(100, Math.max(0, Number(x.score))),
                                  exportedAt:
                                    typeof x.exportedAt === 'string' && !Number.isNaN(Date.parse(x.exportedAt))
                                      ? new Date(Date.parse(x.exportedAt)).toISOString()
                                      : '',
                                }))
                                .slice(0, 50);
                              if (clean.length === 0) return;
                              const merged = [...clean, ...boardEntries]
                                .sort((a, b) => b.score - a.score)
                                .slice(0, 50);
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
                </header>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {[...arenaProblems]
                    .sort((a, b) => Number(b === weekly.problem) - Number(a === weekly.problem))
                    .map((p) => {
                      const isWeekly = p === weekly.problem;
                      const prog = progressMap[p.slug];
                      return (
                        <div key={p.slug} className="bb-card p-5 flex flex-col gap-4">
                          <div className="flex items-start justify-between gap-3">
                            <div className="space-y-1.5 min-w-0">
                              <div
                                className="bb-micro"
                                style={{ color: isWeekly ? 'var(--accent)' : 'var(--muted)' }}
                              >
                                {isWeekly
                                  ? `This week · ends ${formatContestDeadline(weekly.endsAt)}`
                                  : 'Practice'}
                              </div>
                              <h2 className="text-[16px] font-semibold">{p.title}</h2>
                              <p className="text-xs leading-relaxed" style={{ color: 'var(--text-2)' }}>
                                {p.summary}
                              </p>
                            </div>
                            <div className="text-right shrink-0">
                              <div className="font-mono text-[20px] font-semibold tabular-nums">
                                {prog?.bestScore ? prog.bestScore : '—'}
                              </div>
                              <div className="text-xs" style={{ color: 'var(--muted)' }}>
                                Best Pareto
                              </div>
                            </div>
                          </div>
                          <div className="mt-auto">
                            <button
                              type="button"
                              onClick={() => openProblem(p.slug)}
                              className={isWeekly ? 'bb-btn bb-btn-primary text-xs' : 'bb-btn text-xs'}
                            >
                              Open Arena Workspace <ArrowRight size={13} />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                </div>

                <div className="bb-card overflow-hidden">
                  <div className="px-4 py-3 border-b" style={{ borderColor: 'var(--border)' }}>
                    <h2 className="text-[14px] font-semibold">
                      Saved Arena Runs (Local Comparison)
                    </h2>
                    <p className="text-xs mt-0.5" style={{ color: 'var(--muted)' }}>
                      Honour-system only — receipts are parsed locally and not server-verified.
                    </p>
                  </div>
                  {boardEntries.length === 0 ? (
                    <div className="px-4 py-6 text-xs" style={{ color: 'var(--muted)' }}>
                      No saved comparison runs yet. Export your run JSON or import a saved file above.
                    </div>
                  ) : (
                    <div className="bb-table-wrap">
                      <table className="bb-table font-mono text-xs">
                        <thead>
                          <tr>
                            <th>Learner</th>
                            <th>Challenge</th>
                            <th style={{ textAlign: 'right' }}>Pareto Score</th>
                          </tr>
                        </thead>
                        <tbody>
                          {boardEntries.map((row, idx) => (
                            <tr key={`${row.handle}-${row.slug}-${idx}`}>
                              <td>{row.handle}</td>
                              <td>{row.slug}</td>
                              <td className="text-right font-semibold tabular-nums">{row.score}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              /* Problems View — Dense Instrument Table */
              <div className="max-w-[1360px] mx-auto px-4 sm:px-6 py-6 space-y-4">
                <header className="flex flex-wrap items-end justify-between gap-3 pb-3 border-b" style={{ borderColor: 'var(--border)' }}>
                  <div className="space-y-1">
                    <h1 className="text-[28px] font-semibold tracking-[-0.5px] leading-[34px]">
                      Problems
                    </h1>
                    <p className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                      {solvedCount} / {PROBLEMS.length} solved · {filteredProblems.length} shown
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="hidden lg:inline font-mono text-xs" style={{ color: 'var(--muted)' }}>
                      j/k navigate · ↵ open · / search
                    </span>
                    <button type="button" onClick={openRandom} className="bb-btn">
                      <Shuffle size={13} /> Random problem
                    </button>
                  </div>
                </header>

                {/* Filter Bar */}
                <div className="bb-card p-3 space-y-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <label className="relative flex-1 min-w-[220px]">
                      <Search
                        size={14}
                        className="absolute left-2.5 top-1/2 -translate-y-1/2"
                        style={{ color: 'var(--muted)' }}
                      />
                      <input
                        ref={searchInputRef}
                        id="problem-search"
                        name="problem-search"
                        type="search"
                        placeholder="Search title, slug, domain, or tag..."
                        value={searchQuery}
                        onChange={(e) => setSearchQuery(e.target.value)}
                        className="bb-input"
                        style={{ paddingLeft: '2.25rem' }}
                      />
                    </label>

                    <div className="flex items-center gap-1.5">
                      <label htmlFor="sort-problems" className="text-xs" style={{ color: 'var(--muted)' }}>
                        Sort
                      </label>
                      <select
                        id="sort-problems"
                        value={sortKey}
                        onChange={(e) => setSortKey(e.target.value as SortKey)}
                        className="bb-input w-auto text-xs"
                        style={{ minHeight: 34 }}
                      >
                        <option value="difficulty">Difficulty</option>
                        <option value="title">Title</option>
                        <option value="track">Track</option>
                        <option value="score">Best Score</option>
                      </select>
                    </div>

                    {(searchQuery ||
                      trackFilter !== 'all' ||
                      diffFilter !== 'all' ||
                      statusFilter !== 'all' ||
                      onlyBookmarked ||
                      onlyRevision) && (
                      <button type="button" onClick={resetFilters} className="bb-btn text-xs">
                        Clear filters
                      </button>
                    )}
                  </div>

                  {/* Track facet row */}
                  <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by track">
                    <button
                      type="button"
                      aria-pressed={trackFilter === 'all'}
                      onClick={() => setTrackFilter('all')}
                      className="bb-pill"
                    >
                      All <span className="font-mono">{PROBLEMS.length}</span>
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
                        <span className="bb-dot" /> {TRACKS[t.track].label}{' '}
                        <span className="font-mono">{t.total}</span>
                      </button>
                    ))}
                  </div>

                  {/* Difficulty + status row */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t" style={{ borderColor: 'var(--border)' }}>
                    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by difficulty">
                      <button
                        type="button"
                        aria-pressed={diffFilter === 'all'}
                        onClick={() => setDiffFilter('all')}
                        className="bb-pill"
                      >
                        All
                      </button>
                      {(['easy', 'medium', 'hard', 'expert'] as Difficulty[]).map((d) => (
                        <button
                          key={d}
                          type="button"
                          aria-pressed={diffFilter === d}
                          onClick={() => setDiffFilter(d)}
                          className="bb-pill capitalize"
                        >
                          {d} <span className="font-mono">{difficultyCounts[d]}</span>
                        </button>
                      ))}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by status">
                      <button
                        type="button"
                        aria-pressed={statusFilter === 'unsolved'}
                        onClick={() => setStatusFilter((s) => (s === 'unsolved' ? 'all' : 'unsolved'))}
                        className="bb-pill"
                      >
                        Unsolved
                      </button>
                      <button
                        type="button"
                        aria-pressed={statusFilter === 'solved'}
                        onClick={() => setStatusFilter((s) => (s === 'solved' ? 'all' : 'solved'))}
                        className="bb-pill"
                      >
                        Solved
                      </button>
                      <button
                        type="button"
                        aria-pressed={onlyBookmarked}
                        onClick={() => setOnlyBookmarked((b) => !b)}
                        className="bb-pill"
                      >
                        <Bookmark size={12} /> Bookmarked
                      </button>
                      <button
                        type="button"
                        aria-pressed={onlyRevision}
                        onClick={() => setOnlyRevision((r) => !r)}
                        className="bb-pill"
                      >
                        Due Review{revisionDueCount > 0 ? ` (${revisionDueCount})` : ''}
                      </button>
                    </div>
                  </div>
                </div>

                {/* Dense 36px-row Table */}
                <div
                  tabIndex={0}
                  role="region"
                  aria-label="Problems list"
                  className="bb-card bb-table-wrap"
                >
                  <table className="bb-table">
                    <thead>
                      <tr>
                        <th style={{ width: 36 }}>
                          <span className="sr-only">Status</span>
                        </th>
                        <th style={{ width: 44 }}>#</th>
                        <th>Title</th>
                        <th style={{ width: 140 }}>Track</th>
                        <th>Domain</th>
                        <th style={{ width: 90 }}>Difficulty</th>
                        <th style={{ width: 96, textAlign: 'right' }}>Best</th>
                        <th style={{ width: 44, textAlign: 'center' }}>
                          <span className="sr-only">Bookmark</span>
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {pagedProblems.map((p, idx) => {
                        const prog = progressMap[p.slug];
                        const isActiveRow = idx === activeRowIdx;
                        const num = problemIndexMap.get(p.slug) ?? idx + 1;
                        return (
                          <tr
                            key={p.slug}
                            data-active={isActiveRow ? 'true' : undefined}
                            onMouseEnter={() => setActiveRowIdx(idx)}
                          >
                            <td>
                              {prog?.status === 'solved' ? (
                                <CheckCircle2
                                  size={15}
                                  role="img"
                                  aria-label="Solved"
                                  style={{ color: 'var(--ok)' }}
                                />
                              ) : prog?.status === 'attempted' ? (
                                <CircleDot
                                  size={15}
                                  role="img"
                                  aria-label="Attempted"
                                  style={{ color: 'var(--warn)' }}
                                />
                              ) : (
                                <Circle
                                  size={15}
                                  role="img"
                                  aria-label="Not started"
                                  style={{ color: 'var(--border-strong)' }}
                                />
                              )}
                            </td>
                            <td className="font-mono text-xs tabular-nums" style={{ color: 'var(--muted)' }}>
                              {num}
                            </td>
                            <td>
                              <button
                                type="button"
                                onClick={() => openProblem(p.slug)}
                                className="text-left font-medium text-[13px] cursor-pointer hover:underline"
                                style={{ color: 'var(--text)' }}
                              >
                                {p.title}
                              </button>
                            </td>
                            <td className="whitespace-nowrap">
                              <TrackChip track={p.track} />
                            </td>
                            <td className="whitespace-nowrap text-xs" style={{ color: 'var(--text-2)' }}>
                              {p.domain}
                            </td>
                            <td className="whitespace-nowrap">
                              <DifficultyChip difficulty={p.difficulty} />
                            </td>
                            <td className="whitespace-nowrap text-right font-mono text-xs font-medium tabular-nums">
                              {prog?.bestScore ? `${prog.bestScore}/100` : '—'}
                            </td>
                            <td className="text-center">
                              <button
                                type="button"
                                aria-label={
                                  prog?.bookmarked
                                    ? `Remove bookmark for ${p.title}`
                                    : `Bookmark ${p.title}`
                                }
                                aria-pressed={Boolean(prog?.bookmarked)}
                                onClick={() =>
                                  void upsertProgress(p.slug, { bookmarked: !prog?.bookmarked })
                                }
                                className="p-1 cursor-pointer rounded-[3px] hover:bg-[var(--surface-hover)]"
                                style={{ color: prog?.bookmarked ? 'var(--accent)' : 'var(--muted)' }}
                              >
                                <Bookmark size={14} fill={prog?.bookmarked ? 'currentColor' : 'none'} />
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                      {pagedProblems.length === 0 && (
                        <tr>
                          <td colSpan={8} className="px-4 py-10 text-center text-xs" style={{ color: 'var(--muted)' }}>
                            No problems match your current filters.{' '}
                            <button
                              type="button"
                              onClick={resetFilters}
                              className="underline cursor-pointer"
                              style={{ color: 'var(--text)' }}
                            >
                              Reset filters
                            </button>
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>

                {/* Pagination */}
                {filteredProblems.length > PROBLEMS_PAGE_SIZE && (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-mono tabular-nums" style={{ color: 'var(--muted)' }}>
                      Showing {(safePage - 1) * PROBLEMS_PAGE_SIZE + 1}–
                      {Math.min(safePage * PROBLEMS_PAGE_SIZE, filteredProblems.length)} of{' '}
                      {filteredProblems.length}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        className="bb-btn text-xs"
                        style={{ minHeight: 28, padding: '0 8px' }}
                        disabled={safePage <= 1}
                        onClick={() => setPage((p) => Math.max(1, p - 1))}
                      >
                        <ChevronLeft size={13} /> Prev
                      </button>
                      {Array.from({ length: totalPages }, (_, i) => i + 1).map((pNum) => (
                        <button
                          key={pNum}
                          type="button"
                          onClick={() => setPage(pNum)}
                          aria-current={pNum === safePage ? 'page' : undefined}
                          className="bb-btn font-mono text-xs tabular-nums"
                          style={{
                            minHeight: 28,
                            padding: '0 10px',
                            background: pNum === safePage ? 'var(--text)' : 'var(--surface)',
                            borderColor: pNum === safePage ? 'var(--text)' : 'var(--border)',
                            color: pNum === safePage ? 'var(--bg)' : 'var(--text)',
                          }}
                        >
                          {pNum}
                        </button>
                      ))}
                      <button
                        type="button"
                        className="bb-btn text-xs"
                        style={{ minHeight: 28, padding: '0 8px' }}
                        disabled={safePage >= totalPages}
                        onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                      >
                        Next <ChevronRight size={13} />
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </ErrorBoundary>
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        problems={PROBLEMS}
        isDark={isDark}
        onSelectProblem={openProblem}
        onNavigate={(route) => {
          setView(route);
          setMobileNavOpen(false);
        }}
        onRandomProblem={openRandom}
        onToggleTheme={cycleTheme}
        onOpenSync={() => setSyncOpen(true)}
      />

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
