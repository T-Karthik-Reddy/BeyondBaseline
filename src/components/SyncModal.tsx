import React, { useEffect, useRef, useState } from 'react';
import {
  Cloud,
  Download,
  GitBranch,
  HardDrive,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { AppSettings, ExportBundle, ThemePref } from '../types';
import { MAX_IMPORT_BYTES, cleanRuntimeUrl, parseBundleJson } from '../services/validate';
import { DEFAULT_PYODIDE_CDN, buildExportBundle, clearAllLocalData, mergeExportBundles } from '../services/storage';
import { inspectSyncTarget, pullProgressFromGitHub, pushProgressToGitHub, verifyGitHubToken } from '../services/githubSync';
import { downloadTextFile } from '../services/computeExport';

interface SyncModalProps {
  open: boolean;
  settings: AppSettings;
  onClose: () => void;
  onSaveSettings: (next: AppSettings) => Promise<void>;
  onBundleImported: (bundle: ExportBundle) => Promise<void>;
  onResetAll: () => Promise<void>;
}

export const SyncModal: React.FC<SyncModalProps> = ({
  open,
  settings,
  onClose,
  onSaveSettings,
  onBundleImported,
  onResetAll,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [status, setStatus] = useState<{ kind: 'idle' | 'ok' | 'err'; text: string }>({ kind: 'idle', text: '' });
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    const d = dialogRef.current;
    if (!d) return;
    if (open && !d.open) {
      d.showModal();
    } else if (!open && d.open) {
      d.close();
    }
  }, [open]);

  const handleVerify = async () => {
    if (!draft.github.token.trim()) {
      setStatus({ kind: 'err', text: 'Paste a GitHub Personal Access Token first.' });
      return;
    }
    setBusy(true);
    try {
      const user = await verifyGitHubToken(draft.github.token);
      const next: AppSettings = {
        ...draft,
        github: {
          ...draft.github,
          owner: draft.github.owner || user.login,
          lastStatus: `Verified as @${user.login}`,
        },
      };
      setDraft(next);
      await onSaveSettings(next);
      setStatus({ kind: 'ok', text: `Connected to GitHub as @${user.login}. Token stays strictly in your browser.` });
    } catch (e) {
      setStatus({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleSyncNow = async (direction: 'both' | 'pull' | 'push') => {
    setBusy(true);
    try {
      const local = await buildExportBundle();
      let merged = local;
      if (direction === 'pull' || direction === 'both') {
        const remote = await pullProgressFromGitHub(draft.github);
        if (remote) {
          merged = mergeExportBundles(local, remote);
          await onBundleImported(merged);
        } else if (direction === 'pull') {
          setStatus({ kind: 'ok', text: 'No remote progress file found yet — push once to initialize.' });
          setBusy(false);
          return;
        }
      }

      let updatedCfg = draft.github;
      if (direction === 'push' || direction === 'both') {
        const target = await inspectSyncTarget(draft.github);
        if (target.isPublic) {
          const ok = confirm(
            `WARNING: ${target.visibilityLabel}.\n\nPushing will publish your workspace code, notes, and progress publicly. Continue anyway?`
          );
          if (!ok) {
            setStatus({ kind: 'err', text: 'Push cancelled — switch to a private repository first.' });
            setBusy(false);
            return;
          }
        }
        const res = await pushProgressToGitHub(draft.github, merged);
        updatedCfg = {
          ...draft.github,
          ...(res.updatedConfig || {}),
          lastSyncedAt: new Date().toISOString(),
          lastStatus: `Synced (${Object.keys(merged.progress).length} problems)`,
        };
      } else {
        updatedCfg = {
          ...draft.github,
          lastSyncedAt: new Date().toISOString(),
          lastStatus: `Pulled (${Object.keys(merged.progress).length} problems)`,
        };
      }

      const next: AppSettings = { ...draft, github: updatedCfg };
      setDraft(next);
      await onSaveSettings(next);
      setStatus({
        kind: 'ok',
        text: `Sync complete — ${Object.keys(merged.progress).length} problem records and ${merged.submissions.length} submissions merged.`,
      });
    } catch (e) {
      setStatus({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleExportJson = async () => {
    const bundle = await buildExportBundle();
    downloadTextFile(
      `beyondbaseline-backup-${new Date().toISOString().slice(0, 10)}.json`,
      JSON.stringify(bundle, null, 2)
    );
    setStatus({ kind: 'ok', text: 'Downloaded local JSON backup.' });
  };

  const handleImportJson = async (file: File) => {
    try {
      if (file.size > MAX_IMPORT_BYTES) throw new Error('This backup is larger than the 10 MB limit.');
      const parsed = parseBundleJson(await file.text());
      const local = await buildExportBundle();
      const merged = mergeExportBundles(local, parsed);
      await onBundleImported(merged);
      setStatus({ kind: 'ok', text: `Imported & merged ${Object.keys(parsed.progress).length} records.` });
    } catch (e) {
      setStatus({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    }
  };

  const handleDisconnectToken = async () => {
    const next: AppSettings = {
      ...draft,
      github: {
        ...draft.github,
        token: '',
        lastSyncedAt: undefined,
        lastStatus: 'Disconnected',
      },
    };
    setDraft(next);
    await onSaveSettings(next);
    setStatus({ kind: 'ok', text: 'Disconnected GitHub and deleted the saved token from IndexedDB.' });
  };

  const handleSavePrefs = async () => {
    const pyodideIndexUrl = cleanRuntimeUrl(draft.pyodideIndexUrl, '', window.location.href);
    if (!pyodideIndexUrl) {
      setStatus({
        kind: 'err',
        text: 'The runtime URL must be a same-origin path or pinned https://cdn.jsdelivr.net/pyodide/v0.27.5/full/.',
      });
      return;
    }
    await onSaveSettings({ ...draft, pyodideIndexUrl });
    setStatus({ kind: 'ok', text: 'Saved local engine & theme settings.' });
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="sync-modal-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="flex items-center justify-between px-5 py-4 border-b" style={{ borderColor: 'var(--border)' }}>
        <div className="flex items-center gap-2.5">
          <Cloud size={18} style={{ color: 'var(--accent)' }} />
          <h1 id="sync-modal-title" className="text-base font-semibold">
            Zero-Cost Storage, GitHub Sync &amp; Settings
          </h1>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1.5 rounded-lg hover:opacity-80 cursor-pointer"
          style={{ background: 'var(--surface-2)' }}
          aria-label="Close settings modal"
        >
          <X size={16} />
        </button>
      </div>

      <div className="p-5 space-y-6 max-h-[75vh] overflow-y-auto">
        {status.kind !== 'idle' && (
          <div
            className="text-xs px-3.5 py-2.5 rounded-lg border"
            style={{
              background: status.kind === 'ok' ? 'var(--ok-bg)' : 'var(--danger-bg)',
              color: status.kind === 'ok' ? 'var(--ok)' : 'var(--danger)',
              borderColor: status.kind === 'ok' ? 'var(--ok)' : 'var(--danger)',
            }}
          >
            {status.text}
          </div>
        )}

        {/* Section 1: BYO-GitHub Progress Sync */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold flex items-center gap-2">
              <GitBranch size={16} />
              Your Own GitHub Progress Sync ($0 Forever)
            </h2>
            <span className="text-[11px] px-2 py-0.5 rounded-full flex items-center gap-1" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
              <ShieldCheck size={12} /> Browser → api.github.com only
            </span>
          </div>
          <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
            No BeyondBaseline account or database needed. Use a fine-grained GitHub PAT scoped strictly to one private repo (<code>Contents: Read &amp; Write</code>) or Gist (<code>Gists</code>). Your token is stored only in local browser storage and enables both progress sync and one-click <strong>Open in Google Colab</strong> links.
          </p>

          <div className="flex gap-2">
            {(['repo', 'gist'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setDraft({ ...draft, github: { ...draft.github, mode: m } })}
                className="text-xs font-medium px-3 py-1.5 rounded-lg border cursor-pointer"
                style={{
                  background: draft.github.mode === m ? 'var(--accent-soft)' : 'var(--surface)',
                  borderColor: draft.github.mode === m ? 'var(--accent)' : 'var(--border)',
                  color: draft.github.mode === m ? 'var(--accent)' : 'var(--text)',
                }}
              >
                {m === 'repo' ? 'Private/Public Repo (Recommended)' : 'Secret GitHub Gist'}
              </button>
            ))}
          </div>

          <form onSubmit={(e) => e.preventDefault()} className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="text-xs space-y-1 sm:col-span-2">
              <span className="font-medium">GitHub Personal Access Token</span>
              <input
                id="gh-token"
                name="gh-token"
                type="password"
                autoComplete="off"
                placeholder="github_pat_..."
                value={draft.github.token}
                onChange={(e) => setDraft({ ...draft, github: { ...draft.github, token: e.target.value } })}
                className="w-full px-3 py-2 rounded-lg border text-xs font-mono"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              />
            </label>

            <div
              className="sm:col-span-2 flex items-start gap-2.5 text-[11px] leading-relaxed px-3 py-2.5 rounded-lg border"
              style={{
                background: 'var(--danger-bg)',
                borderColor: 'var(--danger)',
                color: 'var(--danger)',
              }}
              role="note"
            >
              <ShieldAlert size={15} className="shrink-0 mt-0.5" />
              <p>
                <strong>Token storage warning:</strong> Because this is a zero-cost static app with no backend, your PAT is stored in{' '}
                <strong>plaintext IndexedDB</strong> on the shared <code>*.github.io</code> origin (no server-side encryption is possible).
                Strongly recommended: use a <strong>fine-grained PAT scoped strictly to one private repo</strong> with a short expiration date,
                and disconnect below when done on shared devices.
              </p>
            </div>

            {draft.github.mode === 'repo' ? (
              <>
                <label className="text-xs space-y-1">
                  <span className="font-medium">GitHub Username / Owner</span>
                  <input
                    id="gh-owner"
                    name="gh-owner"
                    type="text"
                    placeholder="your-username"
                    value={draft.github.owner}
                    onChange={(e) => setDraft({ ...draft, github: { ...draft.github, owner: e.target.value } })}
                    className="w-full px-3 py-2 rounded-lg border text-xs"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  />
                </label>
                <label className="text-xs space-y-1">
                  <span className="font-medium">Repository Name</span>
                  <input
                    id="gh-repo"
                    name="gh-repo"
                    type="text"
                    placeholder="beyondbaseline-progress"
                    value={draft.github.repo}
                    onChange={(e) => setDraft({ ...draft, github: { ...draft.github, repo: e.target.value } })}
                    className="w-full px-3 py-2 rounded-lg border text-xs"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  />
                </label>
                <label className="text-xs space-y-1">
                  <span className="font-medium">Branch</span>
                  <input
                    id="gh-branch"
                    name="gh-branch"
                    type="text"
                    value={draft.github.branch}
                    onChange={(e) => setDraft({ ...draft, github: { ...draft.github, branch: e.target.value } })}
                    className="w-full px-3 py-2 rounded-lg border text-xs"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  />
                </label>
                <label className="text-xs space-y-1">
                  <span className="font-medium">Progress File Path</span>
                  <input
                    id="gh-filepath"
                    name="gh-filepath"
                    type="text"
                    value={draft.github.filePath}
                    onChange={(e) => setDraft({ ...draft, github: { ...draft.github, filePath: e.target.value } })}
                    className="w-full px-3 py-2 rounded-lg border text-xs font-mono"
                    style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                  />
                </label>
              </>
            ) : (
              <label className="text-xs space-y-1 sm:col-span-2">
                <span className="font-medium">Existing Gist ID (leave blank to auto-create secret Gist)</span>
                <input
                  id="gh-gist-id"
                  name="gh-gist-id"
                  type="text"
                  placeholder="optional gist id"
                  value={draft.github.gistId}
                  onChange={(e) => setDraft({ ...draft, github: { ...draft.github, gistId: e.target.value } })}
                  className="w-full px-3 py-2 rounded-lg border text-xs font-mono"
                  style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
                />
              </label>
            )}
          </form>

          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={draft.github.autoSync}
              onChange={(e) => setDraft({ ...draft, github: { ...draft.github, autoSync: e.target.checked } })}
            />
            Auto-sync to GitHub after each graded submission
          </label>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={busy || !draft.github.token.trim()}
              onClick={handleVerify}
              className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer disabled:opacity-50"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              Verify Token
            </button>
            <button
              type="button"
              disabled={busy || !draft.github.token}
              onClick={() => handleSyncNow('both')}
              className="text-xs font-semibold px-3.5 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
              style={
                !draft.github.token
                  ? { background: 'var(--surface-2)', color: 'var(--muted)', border: '1px solid var(--border)' }
                  : { background: 'var(--accent)', color: 'var(--accent-text)' }
              }
            >
              <RefreshCw size={13} className={busy ? 'animate-spin' : ''} />
              Sync &amp; Merge Now
            </button>
            <button
              type="button"
              disabled={busy || !draft.github.token}
              onClick={() => handleSyncNow('pull')}
              className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer disabled:opacity-50"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              Pull
            </button>
            <button
              type="button"
              disabled={busy || !draft.github.token}
              onClick={() => handleSyncNow('push')}
              className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer disabled:opacity-50"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              Push
            </button>
            {(settings.github.token || draft.github.token) && (
              <button
                type="button"
                disabled={busy}
                onClick={handleDisconnectToken}
                className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer disabled:opacity-50 ml-auto"
                style={{ color: 'var(--danger)', borderColor: 'var(--danger)', background: 'var(--surface)' }}
              >
                <Trash2 size={13} /> Disconnect &amp; Delete Token
              </button>
            )}
          </div>
          {draft.github.lastSyncedAt && (
            <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
              Last synced: {new Date(draft.github.lastSyncedAt).toLocaleString()} · {draft.github.lastStatus}
            </p>
          )}
        </section>

        <hr style={{ borderColor: 'var(--border)' }} />

        {/* Section 2: Local IndexedDB Backup */}
        <section className="space-y-3">
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <HardDrive size={16} />
            Local IndexedDB Backup (Offline)
          </h2>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleExportJson}
              className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              <Download size={13} /> Export JSON
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              <Upload size={13} /> Import &amp; Merge JSON
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="application/json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleImportJson(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={async () => {
                if (!confirm('Clear ALL local progress, notes, workspaces, drills, scratchpad, flashcards, and telemetry? Export a backup first!')) return;
                const alsoDisconnect = draft.github.token
                  ? confirm('Also disconnect GitHub and delete your saved token from this browser?')
                  : false;
                await clearAllLocalData({ includeSettings: alsoDisconnect });
                await onResetAll();
                if (alsoDisconnect) {
                  setDraft({ ...draft, github: { ...draft.github, token: '', lastSyncedAt: undefined, lastStatus: 'Disconnected' } });
                }
                setStatus({
                  kind: 'ok',
                  text: alsoDisconnect
                    ? 'Cleared all local data and deleted saved GitHub token.'
                    : 'Cleared all local learning data (remember: remote sync will restore old data unless deleted there too).',
                });
              }}
              className="text-xs font-medium px-3 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer ml-auto"
              style={{ color: 'var(--danger)', borderColor: 'var(--danger)', background: 'var(--surface)' }}
            >
              <Trash2 size={13} /> Clear Local Data
            </button>
          </div>
        </section>

        <hr style={{ borderColor: 'var(--border)' }} />

        {/* Section 3: Engine & Theme */}
        <section className="space-y-3">
          <h2 className="text-sm font-semibold">Runtime &amp; Appearance</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="text-xs space-y-1 sm:col-span-2">
              <label htmlFor="pyodide-url" className="font-medium block">
                Pyodide Runtime Base URL (set to <code>/pyodide/</code> when self-hosting offline)
              </label>
              <input
                id="pyodide-url"
                name="pyodide-url"
                type="text"
                value={draft.pyodideIndexUrl}
                onChange={(e) => setDraft({ ...draft, pyodideIndexUrl: e.target.value })}
                className="w-full px-3 py-2 rounded-lg border text-xs font-mono"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              />
              <button
                type="button"
                onClick={() => setDraft({ ...draft, pyodideIndexUrl: DEFAULT_PYODIDE_CDN })}
                className="text-[11px] underline cursor-pointer"
                style={{ color: 'var(--accent)' }}
              >
                Reset to CDN default
              </button>
            </div>
            <label className="text-xs space-y-1">
              <span className="font-medium">Theme</span>
              <select
                id="app-theme"
                name="app-theme"
                value={draft.theme}
                onChange={(e) => setDraft({ ...draft, theme: e.target.value as ThemePref })}
                className="w-full px-3 py-2 rounded-lg border text-xs"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              >
                <option value="system">Match OS (System)</option>
                <option value="light">Light</option>
                <option value="dark">Dark</option>
              </select>
            </label>
            <label className="text-xs space-y-1">
              <span className="font-medium">Timeout Multiplier (for slower laptops)</span>
              <input
                id="timeout-mult"
                name="timeout-mult"
                type="number"
                min={0.5}
                max={4}
                step={0.25}
                value={draft.timeoutMultiplier}
                onChange={(e) => setDraft({ ...draft, timeoutMultiplier: Number(e.target.value) || 1 })}
                className="w-full px-3 py-2 rounded-lg border text-xs"
                style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
              />
            </label>
          </div>
          <button
            type="button"
            onClick={handleSavePrefs}
            className="text-xs font-semibold px-3.5 py-2 rounded-lg cursor-pointer"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            Save Settings
          </button>
        </section>
      </div>
    </dialog>
  );
};
