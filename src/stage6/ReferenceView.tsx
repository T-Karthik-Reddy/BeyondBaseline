import React, { useState } from 'react';
import { ChevronLeft, ChevronRight, RotateCw } from 'lucide-react';

interface Flashcard {
  id: string;
  pillar: string;
  q: string;
  a: string;
}

const FLASHCARDS: Flashcard[] = [
  { id: 'fc-lse', pillar: 'Gradients & Calculus', q: 'How do you stabilize log-sum-exp against overflow?', a: 'Subtract row max m = max(z) before exp: m + log(Σ exp(z - m)). Every exponent is <= 0.' },
  { id: 'fc-ce-grad', pillar: 'Gradients & Calculus', q: 'What is dL/dz for mean softmax cross-entropy?', a: '(softmax(z) - one_hot(y)) / N.' },
  { id: 'fc-adam-bc', pillar: 'Gradients & Calculus', q: 'Why does Adam divide m and v by (1 - β^t)?', a: 'Because m and v are initialized to 0, biasing early estimates sharply toward 0 without correction.' },
  { id: 'fc-f1', pillar: 'Evaluation Metrics', q: 'When should you prefer PR-AUC & F1 over ROC-AUC / accuracy?', a: 'On heavily imbalanced datasets (e.g. 98:2 fraud), where true negatives dominate accuracy and ROC-AUC.' },
  { id: 'fc-rrf', pillar: 'Evaluation Metrics', q: 'Why does RRF beat adding raw BM25 + cosine scores?', a: 'RRF uses 1-indexed ordinal rank 1/(k+r), so unbounded BM25 scores never overpower bounded [-1, 1] cosine similarity.' },
  { id: 'fc-kv', pillar: 'Probability & Systems', q: 'What is the KV-cache byte footprint formula?', a: '2 (K & V) × layers × kv_heads × head_dim × seq_len × bytes_per_element.' },
  { id: 'fc-psi', pillar: 'Statistical Inference', q: 'Why must PSI reuse training-time bin edges?', a: 'Recomputing quantile bins on the new batch forces uniform proportions in every bin and hides covariate drift.' },
  { id: 'fc-leak', pillar: 'Statistical Inference', q: 'How do you write a black-box test for scaler-before-split leakage?', a: 'Perturb a held-out test row by +10,000 and assert scaler mean / training predictions do not change.' },
];

const FORMULA_PILLARS = [
  {
    title: 'Gradients & Calculus',
    items: [
      ['Stable Softmax', 'p_i = exp(z_i - max(z)) / Σ exp(z_j - max(z))'],
      ['Stable Logit BCE', 'max(z, 0) - z·y + log(1 + exp(-|z|))'],
      ['Softmax + CE Grad', '∂L/∂z = (p - one_hot(y)) / N'],
      ['LayerNorm', 'y = γ · (x - μ) / sqrt(σ² + eps) + β  (axis=-1)'],
    ],
  },
  {
    title: 'Evaluation Metrics',
    items: [
      ['Precision / Recall', 'P = TP / (TP + FP),   R = TP / (TP + FN)'],
      ['F1 Score', 'F1 = 2 · (P · R) / (P + R)'],
      ['Gini Impurity', 'G = 1 - Σ p_c²'],
      ['RRF Fusion', 'score(d) = Σ 1 / (k + rank_1_indexed(d))'],
    ],
  },
  {
    title: 'Probability & LLMs',
    items: [
      ['Scaled Attention', 'softmax((Q @ Kᵀ) / sqrt(D_k)) @ V'],
      ['Top-P Nucleus', 'keep = (cumsum(p_sorted) - p_sorted) < top_p'],
      ['KV-Cache Bytes', '2 · L · H_kv · D_head · S · bytes'],
      ['Bayes Rule', 'P(A|B) = P(B|A) · P(A) / P(B)'],
    ],
  },
  {
    title: 'Statistical Inference',
    items: [
      ['Population Stability Index', 'PSI = Σ (p_i - q_i) · ln(p_i / q_i)'],
      ['Bootstrap SE', 'std(metric on B resamples with replacement)'],
      ['Variance (Population)', 'σ² = (1 / N) · Σ (x_i - μ)²  (ddof=0)'],
      ['Okapi BM25 IDF', 'log((N - df + 0.5) / (df + 0.5) + 1.0)'],
    ],
  },
];

const CHEAT_SHEETS = [
  {
    lib: 'NumPy',
    rows: [
      ['keepdims=True', 'Prevents silent broadcasting errors on mean/var/max along axes.'],
      ['np.log1p(x)', 'High precision for log(1 + x) when |x| is tiny.'],
      ['np.linalg.svd(Xc, full_matrices=False)', 'Better conditioned than forming Xc.T @ Xc for PCA.'],
    ],
  },
  {
    lib: 'Pandas',
    rows: [
      ['df.loc[mask, col]', 'Safe explicit assignment; avoids SettingWithCopyWarning.'],
      ['Group split by entity', 'Split unique user_id values first, never raw multi-row logs.'],
      ['Time-based split', 'Train timestamps strictly < validation timestamps.'],
    ],
  },
  {
    lib: 'scikit-learn',
    rows: [
      ['make_pipeline(StandardScaler(), clf)', 'Guarantees scaler is fit only on each CV train fold.'],
      ['GroupShuffleSplit / StratifiedKFold', 'Prevent entity leakage and preserve rare class ratios.'],
      ['predict_proba(X)[:, 1]', 'Tune threshold on val split instead of assuming 0.50.'],
    ],
  },
  {
    lib: 'PyTorch (Colab / Kaggle)',
    rows: [
      ['model.eval() + torch.no_grad()', 'Disable dropout/BN updates and skip autograd graph retention.'],
      ['loss / accum_steps', 'Scale microbatch loss before .backward() during accumulation.'],
      ['scheduler.step()', 'Call once per optimizer step, never per microbatch.'],
    ],
  },
];

const STORAGE_KEY = 'bb-flashcard-mastery-v1';

function loadMastered(): string[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

export const FlashcardsPanel: React.FC = () => {
  const [idx, setIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [mastered, setMastered] = useState<string[]>(loadMastered);

  const card = FLASHCARDS[idx];
  const isMastered = mastered.includes(card.id);

  const mark = (knowIt: boolean) => {
    const next = knowIt
      ? Array.from(new Set([...mastered, card.id]))
      : mastered.filter((id) => id !== card.id);
    setMastered(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore quota errors
    }
    setFlipped(false);
    setIdx((i) => (i + 1) % FLASHCARDS.length);
  };

  return (
    <div className="space-y-4 max-w-2xl mx-auto">
      <div className="flex items-center justify-between text-xs">
        <span style={{ color: 'var(--muted)' }}>
          Card {idx + 1} / {FLASHCARDS.length} · {card.pillar}
        </span>
        <span className="font-mono font-semibold" style={{ color: 'var(--ok)' }}>
          Mastered: {mastered.length}/{FLASHCARDS.length}
        </span>
      </div>

      <button
        type="button"
        onClick={() => setFlipped((f) => !f)}
        className="w-full min-h-[190px] rounded-2xl border p-6 text-left flex flex-col justify-between cursor-pointer transition-colors"
        style={{
          background: flipped ? 'var(--accent-soft)' : 'var(--surface)',
          borderColor: flipped ? 'var(--accent)' : 'var(--border)',
        }}
      >
        <span className="text-[11px] font-bold uppercase tracking-wide" style={{ color: 'var(--accent)' }}>
          {flipped ? 'Answer' : 'Question'} {isMastered ? '· Mastered' : ''}
        </span>
        <p className="text-base font-semibold leading-snug py-3">{flipped ? card.a : card.q}</p>
        <span className="text-[11px] flex items-center gap-1" style={{ color: 'var(--muted)' }}>
          <RotateCw size={12} /> Click card to flip
        </span>
      </button>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex gap-2">
          <button type="button" onClick={() => { setFlipped(false); setIdx((i) => (i - 1 + FLASHCARDS.length) % FLASHCARDS.length); }} className="text-xs px-3 py-2 rounded-lg border flex items-center gap-1 cursor-pointer" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
            <ChevronLeft size={14} /> Prev
          </button>
          <button type="button" onClick={() => { setFlipped(false); setIdx((i) => (i + 1) % FLASHCARDS.length); }} className="text-xs px-3 py-2 rounded-lg border flex items-center gap-1 cursor-pointer" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
            Next <ChevronRight size={14} />
          </button>
        </div>
        <div className="flex gap-2">
          <button type="button" onClick={() => mark(false)} className="text-xs font-medium px-3 py-2 rounded-lg border cursor-pointer" style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)', color: 'var(--warn)' }}>
            Review Again
          </button>
          <button type="button" onClick={() => mark(true)} className="text-xs font-semibold px-3.5 py-2 rounded-lg cursor-pointer" style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}>
            Got It
          </button>
        </div>
      </div>
    </div>
  );
};

export const FormulasPanel: React.FC = () => (
  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
    {FORMULA_PILLARS.map((pillar) => (
      <section key={pillar.title} className="rounded-xl border p-4 space-y-2.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <h2 className="text-sm font-bold">{pillar.title}</h2>
        <div className="space-y-2">
          {pillar.items.map(([label, expr]) => (
            <div key={label} className="p-2.5 rounded-lg" style={{ background: 'var(--surface-2)' }}>
              <div className="text-[11px] font-semibold" style={{ color: 'var(--muted)' }}>{label}</div>
              <div className="font-mono text-xs mt-0.5 break-words">{expr}</div>
            </div>
          ))}
        </div>
      </section>
    ))}
  </div>
);

export const CheatSheetsPanel: React.FC = () => (
  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
    {CHEAT_SHEETS.map((sheet) => (
      <section key={sheet.lib} className="rounded-xl border p-4 space-y-2.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <h2 className="text-sm font-bold">{sheet.lib}</h2>
        <div className="space-y-2 text-xs">
          {sheet.rows.map(([api, note]) => (
            <div key={api} className="p-2.5 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <code className="font-mono font-semibold" style={{ color: 'var(--accent)' }}>{api}</code>
              <p className="mt-1 leading-relaxed" style={{ color: 'var(--muted)' }}>{note}</p>
            </div>
          ))}
        </div>
      </section>
    ))}
  </div>
);
