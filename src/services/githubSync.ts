import type { ExportBundle, GitHubSyncConfig } from '../types';
import { mergeExportBundles } from './storage.ts';
import { assertSyncTarget, isRecord, isSlug, parseBundleJson } from './validate.ts';

const API = 'https://api.github.com';
const GIST_FILE = 'beyondbaseline-progress.json';
const MAX_GITHUB_RESPONSE_BYTES = 16 * 1024 * 1024;

class GitHubError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function explain(status: number): string {
  if (status === 401) return 'GitHub rejected the token. It may be wrong or expired.';
  if (status === 403) return 'GitHub refused the request. Check the token permissions, or wait if you hit the rate limit.';
  if (status === 404) return 'Not found on GitHub. Check that the repository or Gist exists and the token can access it.';
  if (status === 409) return 'The progress file changed on GitHub during the sync. Please try again.';
  return `GitHub returned an error (${status}).`;
}

async function readJsonResponse(res: Response): Promise<unknown> {
  const declaredLength = Number(res.headers.get('content-length'));
  if (Number.isFinite(declaredLength) && declaredLength > MAX_GITHUB_RESPONSE_BYTES) {
    await res.body?.cancel().catch(() => undefined);
    throw new Error('GitHub response exceeds the 16 MB safety limit. Check the selected sync file.');
  }
  if (!res.body) throw new Error('GitHub returned an empty response.');

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const next = await reader.read();
      if (next.done) break;
      size += next.value.byteLength;
      if (size > MAX_GITHUB_RESPONSE_BYTES) {
        await reader.cancel().catch(() => undefined);
        throw new Error('GitHub response exceeds the 16 MB safety limit. Check the selected sync file.');
      }
      chunks.push(next.value);
    }
  } finally {
    reader.releaseLock();
  }

  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)) as unknown;
  } catch {
    throw new Error('GitHub returned invalid JSON.');
  }
}

async function api(token: string, path: string, init: RequestInit = {}): Promise<unknown> {
  const res = await fetch(`${API}${path}`, {
    ...init,
    cache: 'no-store',
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
    signal: AbortSignal.timeout(20_000),
    headers: {
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      Authorization: `Bearer ${token.trim()}`,
      ...(init.body ? { 'Content-Type': 'application/json' } : {}),
    },
  });
  if (!res.ok) throw new GitHubError(res.status, explain(res.status));
  return readJsonResponse(res);
}

function toBase64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function fromBase64(value: string): string {
  const binary = atob(value.replace(/\s/g, ''));
  return new TextDecoder().decode(Uint8Array.from(binary, (c) => c.charCodeAt(0)));
}

function repoPath(cfg: GitHubSyncConfig, filePath: string): string {
  const path = filePath.split('/').map(encodeURIComponent).join('/');
  return `/repos/${encodeURIComponent(cfg.owner)}/${encodeURIComponent(cfg.repo)}/contents/${path}`;
}

interface RepoFile {
  sha: string;
  text: string;
}

async function readRepoFile(cfg: GitHubSyncConfig, filePath: string): Promise<RepoFile | null> {
  let meta: unknown;
  try {
    meta = await api(cfg.token, `${repoPath(cfg, filePath)}?ref=${encodeURIComponent(cfg.branch)}`);
  } catch (err) {
    if (err instanceof GitHubError && err.status === 404) return null;
    throw err;
  }
  if (!isRecord(meta) || typeof meta.sha !== 'string' || !/^[a-f0-9]{40}$/i.test(meta.sha)) {
    throw new Error('Unexpected reply from GitHub.');
  }
  if (meta.encoding === 'base64' && typeof meta.content === 'string') {
    return { sha: meta.sha, text: fromBase64(meta.content) };
  }
  // The contents endpoint leaves out files over 1 MB, so read those as a blob.
  const blob = await api(
    cfg.token,
    `/repos/${encodeURIComponent(cfg.owner)}/${encodeURIComponent(cfg.repo)}/git/blobs/${encodeURIComponent(meta.sha)}`
  );
  if (!isRecord(blob) || typeof blob.content !== 'string') throw new Error('Unexpected reply from GitHub.');
  return { sha: meta.sha, text: fromBase64(blob.content) };
}

async function writeRepoFile(
  cfg: GitHubSyncConfig,
  filePath: string,
  text: string,
  message: string,
  sha?: string
): Promise<void> {
  await api(cfg.token, repoPath(cfg, filePath), {
    method: 'PUT',
    body: JSON.stringify({ message, content: toBase64(text), branch: cfg.branch, ...(sha ? { sha } : {}) }),
  });
}

async function readGist(cfg: GitHubSyncConfig): Promise<ExportBundle | null> {
  if (!cfg.gistId) return null;
  const gist = await api(cfg.token, `/gists/${encodeURIComponent(cfg.gistId)}`);
  const file = isRecord(gist) && isRecord(gist.files) ? gist.files[GIST_FILE] : undefined;
  if (!isRecord(file) || typeof file.content !== 'string') return null;
  // Refusing is safer than merging half a file and writing the result back.
  if (file.truncated === true) {
    throw new Error('Your progress is too large for a Gist. Switch to repository sync.');
  }
  return parseBundleJson(file.content);
}

export async function verifyGitHubToken(token: string): Promise<{ login: string }> {
  const user = await api(token, '/user');
  if (!isRecord(user) || typeof user.login !== 'string') throw new Error('Unexpected reply from GitHub.');
  return { login: user.login };
}

export interface SyncTargetInfo {
  exists: boolean;
  isPublic: boolean;
  visibilityLabel: string;
}

/** Check repo/Gist visibility before pushing so learners never accidentally publish private code. */
export async function inspectSyncTarget(cfg: GitHubSyncConfig): Promise<SyncTargetInfo> {
  assertSyncTarget(cfg);
  if (cfg.mode === 'gist') {
    if (!cfg.gistId) {
      return { exists: false, isPublic: false, visibilityLabel: 'New secret Gist (anyone with the link can view)' };
    }
    try {
      const gist = await api(cfg.token, `/gists/${encodeURIComponent(cfg.gistId)}`);
      const isPublic = isRecord(gist) && gist.public === true;
      return {
        exists: true,
        isPublic,
        visibilityLabel: isPublic ? 'Public Gist' : 'Secret Gist (anyone with the link can view)',
      };
    } catch (err) {
      if (err instanceof GitHubError && err.status === 404) {
        return { exists: false, isPublic: false, visibilityLabel: 'Gist not found' };
      }
      throw err;
    }
  }
  try {
    const repo = await api(cfg.token, `/repos/${encodeURIComponent(cfg.owner)}/${encodeURIComponent(cfg.repo)}`);
    const isPrivate = isRecord(repo) && repo.private === true;
    return {
      exists: true,
      isPublic: !isPrivate,
      visibilityLabel: isPrivate ? 'Private repository' : 'PUBLIC repository (visible to everyone on the internet)',
    };
  } catch (err) {
    if (err instanceof GitHubError && err.status === 404) {
      return { exists: false, isPublic: false, visibilityLabel: 'Repository not found or inaccessible' };
    }
    throw err;
  }
}

export async function pullProgressFromGitHub(cfg: GitHubSyncConfig): Promise<ExportBundle | null> {
  assertSyncTarget(cfg);
  if (cfg.mode === 'gist') return readGist(cfg);
  const file = await readRepoFile(cfg, cfg.filePath);
  return file ? parseBundleJson(file.text) : null;
}

/** Always merges with the copy on GitHub first, so one device cannot erase another's progress. */
export async function pushProgressToGitHub(
  cfg: GitHubSyncConfig,
  bundle: ExportBundle
): Promise<{ updatedConfig?: Partial<GitHubSyncConfig> }> {
  assertSyncTarget(cfg);

  if (cfg.mode === 'gist') {
    const remote = await readGist(cfg);
    const merged = remote ? mergeExportBundles(bundle, remote) : bundle;
    const body = JSON.stringify({
      description: 'BeyondBaseline progress',
      files: { [GIST_FILE]: { content: JSON.stringify(merged, null, 2) } },
      ...(cfg.gistId ? {} : { public: false }),
    });
    const saved = await api(cfg.token, cfg.gistId ? `/gists/${cfg.gistId}` : '/gists', {
      method: cfg.gistId ? 'PATCH' : 'POST',
      body,
    });
    if (!isRecord(saved) || typeof saved.id !== 'string') throw new Error('Unexpected reply from GitHub.');
    return { updatedConfig: { gistId: saved.id } };
  }

  for (let attempt = 0; ; attempt += 1) {
    const file = await readRepoFile(cfg, cfg.filePath);
    const merged = file ? mergeExportBundles(bundle, parseBundleJson(file.text)) : bundle;
    try {
      await writeRepoFile(cfg, cfg.filePath, JSON.stringify(merged, null, 2), 'Sync progress', file?.sha);
      return {};
    } catch (err) {
      const conflict = err instanceof GitHubError && (err.status === 409 || err.status === 422);
      if (!conflict || attempt >= 1) throw err;
    }
  }
}

export async function pushNotebookForColab(
  cfg: GitHubSyncConfig,
  slug: string,
  notebook: string
): Promise<{ notebookPath: string; colabUrl: string }> {
  assertSyncTarget(cfg);
  if (cfg.mode !== 'repo') throw new Error('Opening in Colab needs repository sync, not a Gist.');
  if (!isSlug(slug)) throw new Error('Invalid problem name.');
  const notebookPath = `notebooks/${slug}.ipynb`;
  const existing = await readRepoFile(cfg, notebookPath);
  await writeRepoFile(cfg, notebookPath, notebook, `Update ${slug} notebook`, existing?.sha);
  const branch = cfg.branch.split('/').map(encodeURIComponent).join('/');
  return {
    notebookPath,
    colabUrl: `https://colab.research.google.com/github/${encodeURIComponent(cfg.owner)}/${encodeURIComponent(cfg.repo)}/blob/${branch}/${notebookPath}`,
  };
}
