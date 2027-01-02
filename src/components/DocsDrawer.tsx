import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Search, X } from 'lucide-react';

interface DocEntry {
  lib: 'NumPy' | 'Pandas' | 'scikit-learn' | 'PyTorch' | 'Python';
  sig: string;
  desc: string;
  example: string;
}

const DOCS: DocEntry[] = [
  { lib: 'NumPy', sig: 'np.linalg.svd(a, full_matrices=False)', desc: 'Thin SVD decomposition: a = U @ diag(S) @ Vt.', example: 'U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)' },
  { lib: 'NumPy', sig: 'np.einsum(subscripts, *operands)', desc: 'Explicit Einstein summation for tensor contractions & attention scores.', example: 'scores = np.einsum("bhd,bkd->bhk", q, k) / np.sqrt(d)' },
  { lib: 'NumPy', sig: 'np.clip(a, a_min, a_max)', desc: 'Clamp array values to avoid log(0) or overflow in softmax/BCE.', example: 'p = np.clip(p, 1e-12, 1.0 - 1e-12)' },
  { lib: 'NumPy', sig: 'np.where(cond, x, y)', desc: 'Vectorized conditional selection without Python loops.', example: 'grad = np.where(z > 0, upstream, 0.0)' },
  { lib: 'NumPy', sig: 'np.allclose(a, b, rtol=1e-5, atol=1e-8)', desc: 'Numerical equality check with tolerances.', example: 'assert np.allclose(grad_analytic, grad_fd, atol=1e-5)' },
  { lib: 'Pandas', sig: 'df.groupby(by).agg(...)', desc: 'Group rows and aggregate named statistics.', example: 'df.groupby("user_id")["amount"].agg(["count", "mean"])' },
  { lib: 'Pandas', sig: 'df.sort_values("ts").groupby("id").shift(1)', desc: 'Leak-free lag feature strictly using past rows.', example: 'df["prev_spend"] = df.sort_values("ts").groupby("user_id")["spend"].shift(1)' },
  { lib: 'Pandas', sig: 'df.drop_duplicates(subset, keep="last")', desc: 'Deduplicate snapshots by entity key.', example: 'df.sort_values("ts").drop_duplicates("user_id", keep="last")' },
  { lib: 'scikit-learn', sig: 'Pipeline([("scaler", StandardScaler()), ("clf", ...)])', desc: 'Fits preprocessing inside each CV fold to prevent leakage.', example: 'pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())])' },
  { lib: 'scikit-learn', sig: 'StratifiedKFold(n_splits=5, shuffle=True, random_state=42)', desc: 'Preserves class ratio across every cross-validation fold.', example: 'for tr, va in StratifiedKFold(5).split(X, y): ...' },
  { lib: 'scikit-learn', sig: 'precision_recall_curve(y_true, y_score)', desc: 'Computes precision/recall across thresholds for imbalanced data.', example: 'p, r, th = precision_recall_curve(y_val, probs)' },
  { lib: 'scikit-learn', sig: 'brier_score_loss(y_true, y_prob)', desc: 'Mean squared error of predicted probabilities (calibration).', example: 'brier = brier_score_loss(y_val, probs)' },
  { lib: 'PyTorch', sig: 'torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)', desc: 'Fused FlashAttention-capable SDPA with causal masking.', example: 'out = F.scaled_dot_product_attention(q, k, v, is_causal=True)' },
  { lib: 'PyTorch', sig: 'with torch.no_grad(): / model.eval()', desc: 'Disable autograd graph & dropout/BN updates during inference.', example: 'model.eval()\nwith torch.no_grad(): logits = model(x)' },
  { lib: 'PyTorch', sig: 'torch.nn.utils.clip_grad_norm_(params, max_norm)', desc: 'Global L2 norm clipping to prevent exploding gradients.', example: 'torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)' },
  { lib: 'Python', sig: 'copy.deepcopy(obj)', desc: 'Recursively clone nested dicts/lists to avoid shared mutation.', example: 'cfg = copy.deepcopy(base_cfg)' },
  { lib: 'Python', sig: 'yield item (generator)', desc: 'Stream items lazily in O(batch_size) memory.', example: 'for chunk in stream_batches(iter(rows), 32): ...' },
  { lib: 'Python', sig: 'defaultdict(list) / Counter(items)', desc: 'O(n) grouping and frequency counting in stdlib collections.', example: 'counts = Counter(tokens).most_common(10)' },
];

export const DocsDrawer: React.FC<{ open: boolean; onClose: () => void }> = ({ open, onClose }) => {
  const [query, setQuery] = useState('');
  const [lib, setLib] = useState<string>('All');
  const inputRef = useRef<HTMLInputElement>(null);
  const lastFocusedRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    lastFocusedRef.current = document.activeElement as HTMLElement | null;
    const t = window.setTimeout(() => inputRef.current?.focus(), 10);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.clearTimeout(t);
      window.removeEventListener('keydown', onKey);
      lastFocusedRef.current?.focus?.();
    };
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return DOCS.filter((d) => {
      if (lib !== 'All' && d.lib !== lib) return false;
      if (!q) return true;
      return `${d.lib} ${d.sig} ${d.desc} ${d.example}`.toLowerCase().includes(q);
    });
  }, [query, lib]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-y-0 right-0 z-40 w-full max-w-md border-l shadow-xl flex flex-col"
      style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
      role="dialog"
      aria-label="Offline API quick reference"
    >
      <div className="flex items-center justify-between px-4 py-3 border-b" style={{ borderColor: 'var(--border)' }}>
        <div className="flex items-center gap-2 text-sm font-bold">
          <BookOpen size={15} style={{ color: 'var(--accent)' }} /> Offline API Quick Reference
        </div>
        <button type="button" onClick={onClose} aria-label="Close docs drawer" className="p-1 rounded cursor-pointer">
          <X size={16} />
        </button>
      </div>

      <div className="p-3 border-b space-y-2" style={{ borderColor: 'var(--border)' }}>
        <label className="relative block">
          <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2" style={{ color: 'var(--muted)' }} />
          <input
            ref={inputRef}
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search svd, clip, groupby, yield..."
            className="w-full pl-8 pr-3 py-1.5 rounded-lg border text-xs"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          />
        </label>
        <div className="flex flex-wrap gap-1">
          {['All', 'NumPy', 'Pandas', 'scikit-learn', 'PyTorch', 'Python'].map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => setLib(l)}
              className="text-[10.5px] font-medium px-2 py-0.5 rounded border cursor-pointer"
              style={{
                background: lib === l ? 'var(--accent-soft)' : 'var(--surface-2)',
                borderColor: lib === l ? 'var(--accent)' : 'var(--border)',
                color: lib === l ? 'var(--accent)' : 'var(--muted)',
              }}
            >
              {l}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
        {filtered.map((d) => (
          <div key={d.sig} className="p-3 rounded-lg border space-y-1" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-semibold uppercase" style={{ color: 'var(--accent)' }}>{d.lib}</span>
            </div>
            <div className="text-xs font-mono font-semibold break-all">{d.sig}</div>
            <p className="text-[11px]" style={{ color: 'var(--muted)' }}>{d.desc}</p>
            <pre className="text-[10.5px] font-mono p-2 rounded border overflow-x-auto" style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}>
              {d.example}
            </pre>
          </div>
        ))}
        {filtered.length === 0 && (
          <p className="text-xs text-center py-8" style={{ color: 'var(--muted)' }}>
            No matching offline reference entries.
          </p>
        )}
      </div>
    </div>
  );
};
