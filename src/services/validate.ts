import type {
  ExportBundle,
  GitHubSyncConfig,
  GradeResult,
  PostedSolution,
  ProblemProgress,
  ReproducibilityMetadata,
  SubmissionRecord,
} from '../types';

/**
 * Everything read from outside the app (backup files, GitHub, pasted receipts) passes through
 * here before it reaches storage or the UI. Unknown fields are dropped, sizes are capped, and
 * keys that could reach Object.prototype are refused.
 */

export const MAX_IMPORT_BYTES = 10 * 1024 * 1024;
const MAX_RECORDS = 5000;
const MAX_NOTES = 20_000;
const MAX_FILE_CHARS = 400_000;
const MAX_FILES = 60;

const SLUG = /^[a-z0-9][a-z0-9-]{0,79}$/;
const FILE_PATH = /^(?!.*\.\.)[A-Za-z0-9_][A-Za-z0-9_./-]{0,119}$/;
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

type Dict = Record<string, unknown>;

export function isRecord(value: unknown): value is Dict {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export const isSlug = (value: unknown): value is string =>
  typeof value === 'string' && SLUG.test(value) && !FORBIDDEN_KEYS.has(value);

export const isSafePath = (value: unknown): value is string =>
  typeof value === 'string' && FILE_PATH.test(value) && !FORBIDDEN_KEYS.has(value);

function text(value: unknown, max: number): string {
  return typeof value === 'string' ? value.slice(0, max) : '';
}

function num(value: unknown, min: number, max: number): number | undefined {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.min(max, Math.max(min, value))
    : undefined;
}

function isoDate(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length > 40) return undefined;
  const ms = Date.parse(value);
  return Number.isNaN(ms) ? undefined : new Date(ms).toISOString();
}

function metrics(value: unknown): Record<string, number | string | boolean> | undefined {
  if (!isRecord(value)) return undefined;
  const out: Record<string, number | string | boolean> = {};
  for (const [key, v] of Object.entries(value).slice(0, 60)) {
    if (FORBIDDEN_KEYS.has(key) || key.length > 80) continue;
    if (typeof v === 'boolean') out[key] = v;
    else if (typeof v === 'number' && Number.isFinite(v)) out[key] = v;
    else if (typeof v === 'string') out[key] = v.slice(0, 200);
  }
  return out;
}

const SOURCES = ['pyodide', 'design-calc', 'colab-kaggle'] as const;

function source(value: unknown): SubmissionRecord['source'] {
  return SOURCES.find((s) => s === value) ?? 'pyodide';
}

export const MAX_SOLUTIONS = 20;
export const MAX_SOLUTION_BODY = 20_000;

function cleanSolution(value: unknown): PostedSolution | null {
  if (!isRecord(value) || !isSlug(value.id)) return null;
  const title = text(value.title, 120).trim();
  const postedAt = isoDate(value.postedAt);
  if (!title || !postedAt) return null;
  return {
    id: value.id,
    title,
    body: text(value.body, MAX_SOLUTION_BODY),
    files: cleanFiles(value.files) ?? {},
    score: num(value.score, 0, 100) ?? 0,
    postedAt,
  };
}

export function cleanProgress(slug: string, value: unknown): ProblemProgress | null {
  if (!isSlug(slug) || !isRecord(value)) return null;
  const status = (['unstarted', 'attempted', 'solved'] as const).find((s) => s === value.status);
  return {
    slug,
    status: status ?? 'unstarted',
    bestScore: num(value.bestScore, 0, 100) ?? 0,
    attempts: Math.floor(num(value.attempts, 0, 1e6) ?? 0),
    bookmarked: value.bookmarked === true,
    notes: text(value.notes, MAX_NOTES),
    lastAttemptAt: isoDate(value.lastAttemptAt),
    solvedAt: isoDate(value.solvedAt),
    nextReviewAt: isoDate(value.nextReviewAt),
    bestMetrics: metrics(value.bestMetrics),
    diagnosisChecked: Array.isArray(value.diagnosisChecked)
      ? value.diagnosisChecked.filter(isSlug).slice(0, 40)
      : undefined,
    hintsRevealed: num(value.hintsRevealed, 0, 50),
    assisted: value.assisted === true ? true : undefined,
    solutions: Array.isArray(value.solutions)
      ? value.solutions
          .slice(0, MAX_SOLUTIONS)
          .map(cleanSolution)
          .filter((s): s is PostedSolution => s !== null)
      : undefined,
    deletedSolutions: Array.isArray(value.deletedSolutions)
      ? value.deletedSolutions.filter(isSlug).slice(0, 200)
      : undefined,
  };
}

export function cleanFiles(value: unknown): Record<string, string> | null {
  if (!isRecord(value)) return null;
  const out: Record<string, string> = {};
  for (const [path, content] of Object.entries(value).slice(0, MAX_FILES)) {
    if (isSafePath(path) && typeof content === 'string' && content.length <= MAX_FILE_CHARS) {
      out[path] = content;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function cleanReproducibility(value: unknown): ReproducibilityMetadata | undefined {
  if (!isRecord(value)) return undefined;
  const seed = num(value.seed, -2_147_483_648, 2_147_483_647);
  if (seed === undefined) return undefined;
  const packages = Array.isArray(value.packages)
    ? value.packages
        .filter((p): p is string => typeof p === 'string')
        .map((p) => p.slice(0, 80))
        .slice(0, 30)
    : [];
  const pythonVersion = typeof value.pythonVersion === 'string' ? value.pythonVersion.slice(0, 40) : undefined;
  return {
    seed,
    artifactHash: text(value.artifactHash, 128),
    runtimeLabel: text(value.runtimeLabel, 120),
    packages,
    ...(pythonVersion ? { pythonVersion } : {}),
  };
}

export function cleanSubmission(value: unknown): SubmissionRecord | null {
  if (!isRecord(value) || !isSlug(value.problemSlug)) return null;
  const timestamp = isoDate(value.timestamp);
  const id = text(value.id, 160);
  if (!timestamp || !id) return null;
  return {
    id,
    problemSlug: value.problemSlug,
    timestamp,
    status: value.status === 'passed' ? 'passed' : 'failed',
    score: num(value.score, 0, 100) ?? 0,
    summary: text(value.summary, 400),
    elapsedMs: num(value.elapsedMs, 0, 1e9),
    relativeSpeed: num(value.relativeSpeed, 0, 1e9),
    diagnosisKillRate: num(value.diagnosisKillRate, 0, 100),
    metrics: metrics(value.metrics),
    source: source(value.source),
    assisted: value.assisted === true ? true : undefined,
    reproducibility: cleanReproducibility(value.reproducibility),
  };
}

/** Newer app versions add these. They are carried through a sync safely (no prototype keys, capped depth/size). */
const PASSTHROUGH_ARRAYS = ['experiments', 'projects', 'interviews', 'eloHistory'] as const;
const PASSTHROUGH_MAPS = ['flashcards', 'drillProgress'] as const;

function sanitizeJsonValue(value: unknown, depth = 0): unknown {
  if (depth > 8) return undefined;
  if (value === null || typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : undefined;
  if (typeof value === 'string') return value.slice(0, MAX_FILE_CHARS);
  if (Array.isArray(value)) {
    return value
      .slice(0, MAX_RECORDS)
      .map((item) => sanitizeJsonValue(item, depth + 1))
      .filter((item) => item !== undefined);
  }
  if (isRecord(value)) {
    const out: Dict = {};
    for (const [k, v] of Object.entries(value).slice(0, 500)) {
      if (FORBIDDEN_KEYS.has(k) || k.length > 160) continue;
      const clean = sanitizeJsonValue(v, depth + 1);
      if (clean !== undefined) out[k] = clean;
    }
    return out;
  }
  return undefined;
}

export function cleanBundle(value: unknown): ExportBundle {
  if (!isRecord(value) || !isRecord(value.progress)) {
    throw new Error('This is not a BeyondBaseline backup: the "progress" section is missing.');
  }
  const progress: ExportBundle['progress'] = {};
  for (const [slug, record] of Object.entries(value.progress).slice(0, MAX_RECORDS)) {
    const clean = cleanProgress(slug, record);
    if (clean) progress[slug] = clean;
  }
  const workspaces: ExportBundle['workspaces'] = {};
  if (isRecord(value.workspaces)) {
    for (const [slug, files] of Object.entries(value.workspaces).slice(0, MAX_RECORDS)) {
      const clean = isSlug(slug) ? cleanFiles(files) : null;
      if (clean) workspaces[slug] = clean;
    }
  }
  const submissions = (Array.isArray(value.submissions) ? value.submissions : [])
    .slice(0, MAX_RECORDS)
    .map(cleanSubmission)
    .filter((s): s is SubmissionRecord => s !== null);

  const extras: Dict = {};
  for (const key of PASSTHROUGH_ARRAYS) {
    if (Array.isArray(value[key])) {
      extras[key] = sanitizeJsonValue(value[key]);
    }
  }
  for (const key of PASSTHROUGH_MAPS) {
    if (isRecord(value[key])) {
      extras[key] = sanitizeJsonValue(value[key]);
    }
  }
  return {
    ...(extras as Partial<ExportBundle>),
    schemaVersion: value.schemaVersion === 2 ? 2 : 1,
    exportedAt: isoDate(value.exportedAt) ?? new Date(0).toISOString(),
    progress,
    workspaces,
    submissions,
  };
}

export function parseBundleJson(raw: string): ExportBundle {
  if (raw.length > MAX_IMPORT_BYTES) throw new Error('This backup is larger than the 10 MB limit.');
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error('This file is not valid JSON.');
  }
  return cleanBundle(parsed);
}

export function cleanGradeResult(value: unknown): GradeResult {
  if (!isRecord(value) || typeof value.passed !== 'boolean') {
    throw new Error('The receipt has no valid grading result.');
  }
  const checks = (Array.isArray(value.checks) ? value.checks : [])
    .filter(isRecord)
    .slice(0, 100)
    .map((c, i) => ({
      id: text(c.id, 80) || `check-${i}`,
      name: text(c.name, 200),
      passed: c.passed === true,
      message: text(c.message, 500),
    }));
  return {
    passed: value.passed,
    score: num(value.score, 0, 100) ?? 0,
    summary: text(value.summary, 400),
    checks,
    metrics: metrics(value.metrics) ?? {},
    elapsedMs: num(value.elapsedMs, 0, 1e9),
    source: 'colab-kaggle',
  };
}

export const PINNED_PYODIDE_ORIGIN = 'https://cdn.jsdelivr.net';
export const PINNED_PYODIDE_PATH = '/pyodide/v0.27.5/full/';

/**
 * The runtime URL decides which code runs, so only same-origin paths or the
 * exact pinned jsDelivr Pyodide v0.27.5 release are accepted.
 */
export function cleanRuntimeUrl(value: unknown, fallback: string, pageUrl: string): string {
  if (typeof value !== 'string' || !value.trim()) return fallback;
  try {
    const page = new URL(pageUrl);
    const url = new URL(value.trim(), page);
    if (url.username || url.password || url.search || url.hash) return fallback;
    const normalizedPath = url.pathname.endsWith('/') ? url.pathname : `${url.pathname}/`;
    const isSameOrigin = url.origin === page.origin;
    const isPinnedCdn =
      url.origin === PINNED_PYODIDE_ORIGIN && normalizedPath === PINNED_PYODIDE_PATH;
    if (!isSameOrigin && !isPinnedCdn) return fallback;
    return url.href.endsWith('/') ? url.href : `${url.href}/`;
  } catch {
    return fallback;
  }
}

export function assertSyncTarget(cfg: GitHubSyncConfig): void {
  if (!cfg.token.trim()) throw new Error('Add a GitHub token first.');
  if (cfg.mode === 'gist') {
    if (cfg.gistId && !/^[a-f0-9]{8,64}$/i.test(cfg.gistId)) throw new Error('That Gist ID is not valid.');
    return;
  }
  if (!/^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/.test(cfg.owner)) throw new Error('Enter a valid GitHub username.');
  if (!/^[A-Za-z0-9._-]{1,100}$/.test(cfg.repo) || /^\.+$/.test(cfg.repo)) {
    throw new Error('Enter a valid repository name.');
  }
  if (!/^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$/.test(cfg.branch)) throw new Error('Enter a valid branch name.');
  if (!isSafePath(cfg.filePath)) throw new Error('Enter a valid progress file path.');
}
