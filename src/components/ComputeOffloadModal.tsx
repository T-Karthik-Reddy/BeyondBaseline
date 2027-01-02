import React, { useEffect, useRef, useState } from 'react';
import { Check, Copy, Cpu, Download, ExternalLink, Upload, X } from 'lucide-react';
import type { GitHubSyncConfig, GradeResult, Problem } from '../types';
import {
  downloadTextFile,
  generateKaggleMetadata,
  generateNotebook,
  parseAndVerifyReceipt,
} from '../services/computeExport';
import { pushNotebookForColab } from '../services/githubSync';

interface ComputeOffloadModalProps {
  open: boolean;
  problem: Problem;
  files: Record<string, string>;
  githubConfig: GitHubSyncConfig;
  onClose: () => void;
  onReceiptImported: (result: GradeResult, runtimeLabel: string) => void;
  onOpenSyncSettings: () => void;
}

export const ComputeOffloadModal: React.FC<ComputeOffloadModalProps> = ({
  open,
  problem,
  files,
  githubConfig,
  onClose,
  onReceiptImported,
  onOpenSyncSettings,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [kaggleUser, setKaggleUser] = useState('your-kaggle-username');
  const [colabUrl, setColabUrl] = useState('');
  const [receiptText, setReceiptText] = useState('');
  const [msg, setMsg] = useState<{ kind: 'idle' | 'ok' | 'err'; text: string }>({ kind: 'idle', text: '' });
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const d = dialogRef.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    else if (!open && d.open) d.close();
  }, [open]);

  const handleDownloadIpynb = () => {
    const nb = generateNotebook(problem, files);
    downloadTextFile(`${problem.slug}.ipynb`, nb, 'application/x-ipynb+json');
    setMsg({
      kind: 'ok',
      text: `Downloaded ${problem.slug}.ipynb — upload to colab.research.google.com or kaggle.com/code and Run All.`,
    });
  };

  const handleDownloadKaggleMeta = () => {
    const meta = generateKaggleMetadata(problem, kaggleUser.trim() || 'your-kaggle-username');
    downloadTextFile('kernel-metadata.json', meta, 'application/json');
    setMsg({
      kind: 'ok',
      text: 'Downloaded kernel-metadata.json. Place it alongside the .ipynb file and run `kaggle kernels push -p .`.',
    });
  };

  const handlePushToColab = async () => {
    setBusy(true);
    try {
      const nb = generateNotebook(problem, files);
      const res = await pushNotebookForColab(githubConfig, problem.slug, nb);
      setColabUrl(res.colabUrl);
      setMsg({
        kind: 'ok',
        text: `Pushed ${res.notebookPath} to your GitHub repo! Click "Open in Google Colab" below.`,
      });
    } catch (e) {
      setMsg({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  };

  const handleImportReceipt = async (raw: string) => {
    try {
      const receipt = await parseAndVerifyReceipt(raw, problem.slug);
      // Reject exact replay of a previously imported receipt
      const hashBuf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw.trim()));
      const receiptHash = [...new Uint8Array(hashBuf)].map((b) => b.toString(16).padStart(2, '0')).join('');
      let seen: string[] = [];
      try {
        const stored = localStorage.getItem('bb-imported-receipts-v1');
        if (stored) {
          const parsed: unknown = JSON.parse(stored);
          if (Array.isArray(parsed)) seen = parsed.filter((x): x is string => typeof x === 'string');
        }
      } catch {
        // ignore
      }
      if (seen.includes(receiptHash)) {
        throw new Error('This receipt was already imported (replay rejected).');
      }
      try {
        localStorage.setItem('bb-imported-receipts-v1', JSON.stringify([receiptHash, ...seen].slice(0, 200)));
      } catch {
        // ignore quota
      }
      onReceiptImported(receipt.result, `${receipt.runtime.toUpperCase()} (${receipt.deviceInfo})`);
      setMsg({
        kind: 'ok',
        text: `Recorded unverified self-reported receipt from ${receipt.runtime.toUpperCase()} (checksum OK, not cryptographically signed). Score: ${receipt.result.score}/100.`,
      });
      setReceiptText('');
    } catch (e) {
      setMsg({ kind: 'err', text: e instanceof Error ? e.message : String(e) });
    }
  };

  const copyCli = async () => {
    await navigator.clipboard.writeText(`kaggle kernels push -p ./${problem.slug}-kaggle`);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="offload-modal-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="flex items-center justify-between px-5 py-4 border-b" style={{ borderColor: 'var(--border)' }}>
        <div className="flex items-center gap-2.5">
          <Cpu size={18} style={{ color: 'var(--accent)' }} />
          <h1 id="offload-modal-title" className="text-base font-semibold">
            Run on Your Free Colab / Kaggle CPU or GPU
          </h1>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1.5 rounded-lg cursor-pointer"
          style={{ background: 'var(--surface-2)' }}
          aria-label="Close compute offload dialog"
        >
          <X size={16} />
        </button>
      </div>

      <div className="p-5 space-y-5 max-h-[75vh] overflow-y-auto">
        <p className="text-xs leading-relaxed" style={{ color: 'var(--muted)' }}>
          BeyondBaseline never charges for compute or rents GPUs. Export your current workspace as a self-contained Jupyter notebook, run it on <strong>Google Colab</strong> (free T4) or <strong>Kaggle Notebooks</strong> (free GPU/CPU quota), then import the generated receipt JSON back here to record your run.
        </p>

        {msg.kind !== 'idle' && (
          <div
            className="text-xs px-3.5 py-2.5 rounded-lg border"
            style={{
              background: msg.kind === 'ok' ? 'var(--ok-bg)' : 'var(--danger-bg)',
              color: msg.kind === 'ok' ? 'var(--ok)' : 'var(--danger)',
              borderColor: msg.kind === 'ok' ? 'var(--ok)' : 'var(--danger)',
            }}
          >
            {msg.text}
          </div>
        )}

        {/* Option 1: Direct Notebook Download & One-Click GitHub->Colab */}
        <section className="p-4 rounded-xl border space-y-3" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>
          <h2 className="text-sm font-semibold">1. Export Notebook (.ipynb)</h2>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleDownloadIpynb}
              className="text-xs font-semibold px-3.5 py-2 rounded-lg flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
            >
              <Download size={14} /> Download {problem.slug}.ipynb
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={githubConfig.token && githubConfig.mode === 'repo' ? handlePushToColab : onOpenSyncSettings}
              className="text-xs font-medium px-3.5 py-2 rounded-lg border flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            >
              <ExternalLink size={14} />
              {githubConfig.token && githubConfig.mode === 'repo'
                ? busy ? 'Pushing...' : 'Push to GitHub → Open in Colab'
                : 'Connect GitHub for 1-Click Colab'}
            </button>
          </div>
          {colabUrl && (
            <a
              href={colabUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-semibold underline"
              style={{ color: 'var(--accent)' }}
            >
              <ExternalLink size={13} /> Open directly in Google Colab
            </a>
          )}
        </section>

        {/* Option 2: Kaggle CLI Bundle */}
        <section className="p-4 rounded-xl border space-y-3" style={{ borderColor: 'var(--border)' }}>
          <h2 className="text-sm font-semibold">2. Kaggle Notebooks Bundle</h2>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              id="kaggle-username"
              name="kaggle-username"
              aria-label="Kaggle username"
              type="text"
              value={kaggleUser}
              onChange={(e) => setKaggleUser(e.target.value)}
              placeholder="your-kaggle-username"
              className="flex-1 px-3 py-1.5 rounded-lg border text-xs"
              style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            />
            <button
              type="button"
              onClick={handleDownloadKaggleMeta}
              className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <Download size={13} /> kernel-metadata.json
            </button>
          </div>
          <div className="flex items-center gap-2 text-[11px] font-mono px-3 py-2 rounded-lg" style={{ background: 'var(--surface-2)' }}>
            <span className="truncate flex-1">kaggle kernels push -p ./{problem.slug}-kaggle</span>
            <button type="button" onClick={copyCli} className="cursor-pointer p-1" aria-label="Copy Kaggle CLI command">
              {copied ? <Check size={13} style={{ color: 'var(--ok)' }} /> : <Copy size={13} />}
            </button>
          </div>
        </section>

        {/* Option 3: Import Receipt Back */}
        <section className="p-4 rounded-xl border space-y-3" style={{ borderColor: 'var(--border)' }}>
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">3. Import Colab / Kaggle Receipt</h2>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="text-xs font-medium px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            >
              <Upload size={12} /> Upload JSON
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="application/json"
              className="hidden"
              onChange={async (e) => {
                const f = e.target.files?.[0];
                if (f) await handleImportReceipt(await f.text());
                e.target.value = '';
              }}
            />
          </div>
          <textarea
            id="compute-receipt-input"
            name="compute-receipt-input"
            aria-label="Paste receipt JSON"
            rows={3}
            placeholder="Paste receipt JSON printed at the bottom of the notebook..."
            value={receiptText}
            onChange={(e) => setReceiptText(e.target.value)}
            className="w-full p-2.5 rounded-lg border text-xs font-mono"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          />
          <button
            type="button"
            disabled={!receiptText.trim()}
            onClick={() => handleImportReceipt(receiptText)}
            className="text-xs font-semibold px-3.5 py-2 rounded-lg cursor-pointer disabled:opacity-40"
            style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
          >
            Log Unverified Remote Run
          </button>
        </section>
      </div>
    </dialog>
  );
};
