import type { AppSettings, ExportBundle, ProblemProgress, SubmissionRecord } from '../types';
import { MAX_SOLUTIONS, cleanRuntimeUrl, isRecord } from './validate.ts';

/** Keep this version in step with PYODIDE_VERSION in public/sw.js. */
export const DEFAULT_PYODIDE_CDN = 'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/';

export const DEFAULT_SETTINGS: AppSettings = {
  theme: 'system',
  pyodideIndexUrl: DEFAULT_PYODIDE_CDN,
  timeoutMultiplier: 1,
  github: {
    mode: 'repo',
    token: '',
    owner: '',
    repo: 'beyondbaseline-progress',
    branch: 'main',
    filePath: 'beyondbaseline-progress.json',
    gistId: '',
    autoSync: false,
  },
};

const DB_NAME = 'beyondbaseline-workbench';
const DB_VERSION = 1;
/** Submissions grow forever, so reads use an index and writes trim the oldest records. */
const RECENT_LIMIT = 200;
const KEEP_SUBMISSIONS = 1000;

type StoreName = 'progress' | 'workspaces' | 'submissions' | 'kv';

let dbPromise: Promise<IDBDatabase> | null = null;

function openDb(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      db.createObjectStore('progress', { keyPath: 'slug' });
      db.createObjectStore('workspaces', { keyPath: 'slug' });
      const subs = db.createObjectStore('submissions', { keyPath: 'id' });
      subs.createIndex('timestamp', 'timestamp');
      db.createObjectStore('kv', { keyPath: 'key' });
    };
    req.onsuccess = () => {
      const db = req.result;
      // Let another tab upgrade the database instead of blocking it.
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };
    req.onerror = () => reject(req.error ?? new Error('Could not open local storage.'));
    req.onblocked = () => reject(new Error('Close other BeyondBaseline tabs and reload.'));
  });
  dbPromise.catch(() => {
    dbPromise = null;
  });
  return dbPromise;
}

function done(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Local storage write failed.'));
    tx.onabort = () => reject(tx.error ?? new Error('Local storage write was cancelled.'));
  });
}

function result<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Local storage read failed.'));
  });
}

async function put(store: StoreName, value: unknown): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(store, 'readwrite');
  tx.objectStore(store).put(value);
  await done(tx);
}

async function getAll<T>(store: StoreName): Promise<T[]> {
  const db = await openDb();
  return result(db.transaction(store).objectStore(store).getAll() as IDBRequest<T[]>);
}

export async function loadAllProgress(): Promise<Record<string, ProblemProgress>> {
  const rows = await getAll<ProblemProgress>('progress');
  return Object.fromEntries(rows.map((r) => [r.slug, r]));
}

export async function loadAllWorkspaces(): Promise<Record<string, Record<string, string>>> {
  const rows = await getAll<{ slug: string; files: Record<string, string> }>('workspaces');
  return Object.fromEntries(rows.map((r) => [r.slug, r.files]));
}

export async function loadAllSubmissions(limit = RECENT_LIMIT): Promise<SubmissionRecord[]> {
  const db = await openDb();
  const index = db.transaction('submissions').objectStore('submissions').index('timestamp');
  return new Promise((resolve, reject) => {
    const out: SubmissionRecord[] = [];
    const req = index.openCursor(null, 'prev');
    req.onerror = () => reject(req.error ?? new Error('Local storage read failed.'));
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor || out.length >= limit) {
        resolve(out);
        return;
      }
      out.push(cursor.value as SubmissionRecord);
      cursor.continue();
    };
  });
}

export async function loadSettings(): Promise<AppSettings> {
  const db = await openDb();
  const row = (await result(db.transaction('kv').objectStore('kv').get('settings'))) as
    | { value?: unknown }
    | undefined;
  return normalizeSettings(row?.value, location.href);
}

export function normalizeSettings(value: unknown, pageUrl: string): AppSettings {
  if (!isRecord(value)) return DEFAULT_SETTINGS;
  const saved = value as Partial<AppSettings>;
  const multiplier = Number(saved.timeoutMultiplier);
  return {
    theme: saved.theme === 'light' || saved.theme === 'dark' ? saved.theme : 'system',
    pyodideIndexUrl: cleanRuntimeUrl(saved.pyodideIndexUrl, DEFAULT_PYODIDE_CDN, pageUrl),
    timeoutMultiplier: Number.isFinite(multiplier) ? Math.min(4, Math.max(0.5, multiplier)) : 1,
    github: { ...DEFAULT_SETTINGS.github, ...(isRecord(saved.github) ? saved.github : {}) },
  };
}

export const saveSettings = (settings: AppSettings): Promise<void> =>
  put('kv', { key: 'settings', value: normalizeSettings(settings, location.href) });

export const saveProgress = (progress: ProblemProgress): Promise<void> => put('progress', progress);

export const saveWorkspace = (slug: string, files: Record<string, string>): Promise<void> =>
  put('workspaces', { slug, files });

export async function saveSubmission(sub: SubmissionRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction('submissions', 'readwrite');
  const store = tx.objectStore('submissions');
  store.put(sub);
  const count = store.count();
  count.onsuccess = () => {
    let extra = count.result - KEEP_SUBMISSIONS;
    if (extra <= 0) return;
    const oldest = store.index('timestamp').openCursor();
    oldest.onsuccess = () => {
      const cursor = oldest.result;
      if (!cursor || extra-- <= 0) return;
      cursor.delete();
      cursor.continue();
    };
  };
  await done(tx);
}

/** Settings are left out on purpose: the GitHub token must never end up in a backup or a repo. */
export async function buildExportBundle(): Promise<ExportBundle> {
  const [progress, workspaces, submissions] = await Promise.all([
    loadAllProgress(),
    loadAllWorkspaces(),
    loadAllSubmissions(KEEP_SUBMISSIONS),
  ]);
  return { schemaVersion: 1, exportedAt: new Date().toISOString(), progress, workspaces, submissions };
}

export async function applyExportBundle(bundle: ExportBundle): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(['progress', 'workspaces', 'submissions'], 'readwrite');
  for (const p of Object.values(bundle.progress)) tx.objectStore('progress').put(p);
  for (const [slug, files] of Object.entries(bundle.workspaces)) {
    tx.objectStore('workspaces').put({ slug, files });
  }
  for (const s of bundle.submissions) tx.objectStore('submissions').put(s);
  await done(tx);
}

/** Clears learning data only. Settings, including the sync connection, stay. */
export async function clearAllLocalData(): Promise<void> {
  const db = await openDb();
  const names: StoreName[] = ['progress', 'workspaces', 'submissions'];
  const tx = db.transaction(names, 'readwrite');
  for (const name of names) tx.objectStore(name).clear();
  await done(tx);
}

const later = (a?: string, b?: string): string | undefined => (!a ? b : !b ? a : a > b ? a : b);
const earlier = (a?: string, b?: string): string | undefined => (!a ? b : !b ? a : a < b ? a : b);

/** Every post from both devices, except the ones deleted on either. */
function mergeSolutions(a: ProblemProgress, b: ProblemProgress): Pick<ProblemProgress, 'solutions' | 'deletedSolutions'> {
  const deleted = new Set([...(a.deletedSolutions ?? []), ...(b.deletedSolutions ?? [])]);
  const byId = new Map([...(a.solutions ?? []), ...(b.solutions ?? [])].map((s) => [s.id, s]));
  const kept = [...byId.values()]
    .filter((s) => !deleted.has(s.id))
    .sort((x, y) => y.postedAt.localeCompare(x.postedAt))
    .slice(0, MAX_SOLUTIONS);
  return {
    solutions: kept.length > 0 ? kept : undefined,
    deletedSolutions: deleted.size > 0 ? [...deleted].slice(-200) : undefined,
  };
}

function mergeProgress(local: ProblemProgress, remote: ProblemProgress): ProblemProgress {
  const remoteIsNewer = (remote.lastAttemptAt ?? '') > (local.lastAttemptAt ?? '');
  const newer = remoteIsNewer ? remote : local;
  const older = remoteIsNewer ? local : remote;
  const rank = { unstarted: 0, attempted: 1, solved: 2 } as const;
  return {
    ...older,
    ...newer,
    status: rank[local.status] >= rank[remote.status] ? local.status : remote.status,
    bestScore: Math.max(local.bestScore, remote.bestScore),
    bestMetrics: local.bestScore >= remote.bestScore ? local.bestMetrics : remote.bestMetrics,
    attempts: Math.max(local.attempts, remote.attempts),
    bookmarked: newer.bookmarked || older.bookmarked,
    notes: newer.notes || older.notes,
    ...mergeSolutions(local, remote),
    lastAttemptAt: later(local.lastAttemptAt, remote.lastAttemptAt),
    solvedAt: earlier(local.solvedAt, remote.solvedAt),
  };
}

export function mergeExportBundles(local: ExportBundle, remote: ExportBundle): ExportBundle {
  const progress = { ...remote.progress };
  const workspaces = { ...remote.workspaces };
  for (const [slug, mine] of Object.entries(local.progress)) {
    const theirs = remote.progress[slug];
    progress[slug] = theirs ? mergeProgress(mine, theirs) : mine;
  }
  for (const [slug, files] of Object.entries(local.workspaces)) {
    const mineAt = local.progress[slug]?.lastAttemptAt ?? '';
    const theirsAt = remote.progress[slug]?.lastAttemptAt ?? '';
    // Keep this device's code unless the other copy was submitted more recently.
    if (!remote.workspaces[slug] || mineAt >= theirsAt) workspaces[slug] = files;
  }
  const byId = new Map<string, SubmissionRecord>();
  for (const s of [...remote.submissions, ...local.submissions]) byId.set(s.id, s);
  const submissions = [...byId.values()]
    .sort((a, b) => b.timestamp.localeCompare(a.timestamp))
    .slice(0, KEEP_SUBMISSIONS);
  return {
    ...remote,
    ...local,
    schemaVersion: Math.max(local.schemaVersion, remote.schemaVersion) as 1 | 2,
    exportedAt: new Date().toISOString(),
    progress,
    workspaces,
    submissions,
  };
}

const dayKey = (d: Date): string => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;

/** Days in a row with a submission, in local time. Today only counts once something is submitted. */
export function computeStreak(submissions: SubmissionRecord[], now = new Date()): number {
  const days = new Set(submissions.map((s) => dayKey(new Date(s.timestamp))));
  const cursor = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 12);
  if (!days.has(dayKey(cursor))) cursor.setDate(cursor.getDate() - 1);
  let streak = 0;
  while (days.has(dayKey(cursor))) {
    streak += 1;
    cursor.setDate(cursor.getDate() - 1);
  }
  return streak;
}
