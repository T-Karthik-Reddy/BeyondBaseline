import React, { useMemo, useState } from 'react';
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
  { id: 'fc-accum', pillar: 'Gradients & Calculus', q: 'What happens if gradient accumulation forgets to divide by K microbatches?', a: 'Gradients scale by K, multiplying the effective learning rate by K and causing unstable updates.' },
  { id: 'fc-f1', pillar: 'Evaluation Metrics', q: 'When should you prefer PR-AUC & F1 over ROC-AUC / accuracy?', a: 'On heavily imbalanced datasets (e.g. 98:2 fraud), where true negatives dominate accuracy and ROC-AUC.' },
  { id: 'fc-rrf', pillar: 'Evaluation Metrics', q: 'Why does RRF beat adding raw BM25 + cosine scores?', a: 'RRF uses 1-indexed ordinal rank 1/(k+r), so unbounded BM25 scores never overpower bounded [-1, 1] cosine similarity.' },
  { id: 'fc-brier', pillar: 'Evaluation Metrics', q: 'What does Expected Calibration Error (ECE) measure?', a: 'The weighted average gap between predicted confidence and empirical accuracy across probability bins.' },
  { id: 'fc-mcnemar', pillar: 'Statistical Inference', q: 'Which counts does McNemar\'s test use to compare two classifiers on the same test set?', a: 'Only discordant pairs: b (A right, B wrong) and c (A wrong, B right).' },
  { id: 'fc-kv', pillar: 'Probability & Systems', q: 'What is the KV-cache byte footprint formula?', a: '2 (K & V) × layers × kv_heads × head_dim × seq_len × bytes_per_element.' },
  { id: 'fc-rope', pillar: 'Probability & Systems', q: 'Why does RoPE encode relative token position naturally?', a: 'Rotating Q at position m and K at position n makes Q·K depend only on the angle difference (m - n).' },
  { id: 'fc-top-p', pillar: 'Probability & Systems', q: 'How do you avoid off-by-one bugs in nucleus (top-p) sampling?', a: 'Keep tokens where cumsum(p_sorted) - p_sorted < top_p (always keeping at least the top-1 token).' },
  { id: 'fc-agent', pillar: 'Probability & Systems', q: 'Name three essential guards for a tool-calling agent loop.', a: 'Hard step budget (charging failed calls), honest error propagation, and repeated-call loop guard.' },
  { id: 'fc-psi', pillar: 'Statistical Inference', q: 'Why must PSI reuse training-time bin edges?', a: 'Recomputing quantile bins on the new batch forces uniform proportions in every bin and hides covariate drift.' },
  { id: 'fc-leak', pillar: 'Statistical Inference', q: 'How do you write a black-box test for scaler-before-split leakage?', a: 'Perturb a held-out test row by +10,000 and assert scaler mean / training predictions do not change.' },
  { id: 'fc-phack', pillar: 'Statistical Inference', q: 'What is the family-wise false-positive rate for m independent null tests at α = 0.05?', a: '1 - (1 - 0.05)^m. For m = 20 trials, that is 64.2% chance of a spurious "significant" result.' },
  { id: 'fc-bpe', pillar: 'Probability & Systems', q: 'In what order must BPE encode() apply learned merges?', a: 'Strictly in the order they were learned during training (lowest merge rank first), not by frequency in the new text.' },
];

interface Sm2State {
  reps: number;
  intervalDays: number;
  ease: number;
  dueAt: number;
}

const STORAGE_KEY = 'bb-flashcard-sm2-v1';
const DAY_MS = 86_400_000;

function loadSm2(): Record<string, Sm2State> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const out: Record<string, Sm2State> = {};
    for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
      if (!v || typeof v !== 'object') continue;
      const st = v as Record<string, unknown>;
      if (
        typeof st.reps === 'number' &&
        typeof st.intervalDays === 'number' &&
        typeof st.ease === 'number' &&
        typeof st.dueAt === 'number'
      ) {
        out[k] = {
          reps: Math.max(0, Math.floor(st.reps)),
          intervalDays: Math.max(0, st.intervalDays),
          ease: Math.min(3.5, Math.max(1.3, st.ease)),
          dueAt: st.dueAt,
        };
      }
    }
    return out;
  } catch {
    return {};
  }
}

function nextSm2(prev: Sm2State | undefined, quality: 1 | 3 | 4 | 5): Sm2State {
  const ease0 = prev?.ease ?? 2.5;
  const reps0 = prev?.reps ?? 0;
  const int0 = prev?.intervalDays ?? 0;

  if (quality < 3) {
    return { reps: 0, intervalDays: 0, ease: Math.max(1.3, ease0 - 0.2), dueAt: Date.now() + 60_000 };
  }
  const reps = reps0 + 1;
  const intervalDays =
    reps === 1 ? 1 : reps === 2 ? (quality === 3 ? 3 : 6) : Math.max(1, Math.round(int0 * ease0 * (quality === 5 ? 1.25 : quality === 3 ? 0.85 : 1)));
  const ease = Math.min(3.5, Math.max(1.3, ease0 + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))));
  return { reps, intervalDays, ease, dueAt: Date.now() + intervalDays * DAY_MS };
}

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
      ['McNemar χ² (corr.)', '(|b − c| − 1)² / (b + c)'],
      ['FWER (m null tests)', '1 − (1 − α)^m'],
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

export const FlashcardsPanel: React.FC = () => {
  const [pillarFilter, setPillarFilter] = useState<string>('all');
  const [onlyDue, setOnlyDue] = useState(false);
  const [idx, setIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [sm2Map, setSm2Map] = useState<Record<string, Sm2State>>(loadSm2);

  const pillars = useMemo(() => ['all', ...new Set(FLASHCARDS.map((c) => c.pillar))], []);
  const now = Date.now();
  const dueCount = FLASHCARDS.filter((c) => !sm2Map[c.id] || sm2Map[c.id].dueAt <= now).length;
  const masteredCount = FLASHCARDS.filter((c) => (sm2Map[c.id]?.reps ?? 0) >= 1).length;

  const deck = useMemo(() => {
    const t = Date.now();
    return FLASHCARDS.filter((c) => {
      if (pillarFilter !== 'all' && c.pillar !== pillarFilter) return false;
      if (onlyDue && sm2Map[c.id] && sm2Map[c.id].dueAt > t) return false;
      return true;
    });
  }, [pillarFilter, onlyDue, sm2Map]);

  const card = deck[idx % Math.max(1, deck.length)] || FLASHCARDS[0];
  const cardState = sm2Map[card.id];

  const grade = (q: 1 | 3 | 4 | 5) => {
    const updated = { ...sm2Map, [card.id]: nextSm2(cardState, q) };
    setSm2Map(updated);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    } catch {
      // ignore quota errors
    }
    setFlipped(false);
    setIdx((i) => (i + 1) % Math.max(1, deck.length));
  };

  return (
    <div className="space-y-4 max-w-2xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          <select
            id="fc-pillar"
            name="fc-pillar"
            aria-label="Filter flashcards by pillar"
            value={pillarFilter}
            onChange={(e) => {
              setPillarFilter(e.target.value);
              setIdx(0);
              setFlipped(false);
            }}
            className="px-2.5 py-1.5 rounded-lg border"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
          >
            {pillars.map((p) => (
              <option key={p} value={p}>{p === 'all' ? 'All Pillars' : p}</option>
            ))}
          </select>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input id="fc-due" name="fc-due" type="checkbox" checked={onlyDue} onChange={(e) => { setOnlyDue(e.target.checked); setIdx(0); }} />
            Due Now ({dueCount})
          </label>
        </div>
        <span className="font-mono font-semibold" style={{ color: 'var(--ok)' }}>
          Reviewed: {masteredCount}/{FLASHCARDS.length}
        </span>
      </div>

      {deck.length === 0 ? (
        <div className="rounded-2xl border p-8 text-center text-xs space-y-2" style={{ background: 'var(--surface)', borderColor: 'var(--border)', color: 'var(--muted)' }}>
          <p>No cards due right now in this filter! Uncheck <strong>Due Now</strong> to practice early.</p>
        </div>
      ) : (
        <>
          <div className="flex items-center justify-between text-[11px]" style={{ color: 'var(--muted)' }}>
            <span>Card {(idx % deck.length) + 1} / {deck.length} · {card.pillar}</span>
            <span className="font-mono">
              {cardState ? `interval ${cardState.intervalDays}d · ease ${cardState.ease.toFixed(2)}` : 'New card'}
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
              {flipped ? 'Answer' : 'Question'}
            </span>
            <p className="text-base font-semibold leading-snug py-3">{flipped ? card.a : card.q}</p>
            <span className="text-[11px] flex items-center gap-1" style={{ color: 'var(--muted)' }}>
              <RotateCw size={12} /> Click card to flip
            </span>
          </button>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex gap-1.5">
              <button type="button" onClick={() => { setFlipped(false); setIdx((i) => (i - 1 + deck.length) % deck.length); }} className="text-xs px-2.5 py-2 rounded-lg border flex items-center gap-1 cursor-pointer" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                <ChevronLeft size={14} /> Prev
              </button>
              <button type="button" onClick={() => { setFlipped(false); setIdx((i) => (i + 1) % deck.length); }} className="text-xs px-2.5 py-2 rounded-lg border flex items-center gap-1 cursor-pointer" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
                Next <ChevronRight size={14} />
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              <button type="button" onClick={() => grade(1)} className="text-xs font-medium px-2.5 py-2 rounded-lg border cursor-pointer" style={{ background: 'var(--danger-bg)', borderColor: 'var(--danger)', color: 'var(--danger)' }}>
                Again
              </button>
              <button type="button" onClick={() => grade(3)} className="text-xs font-medium px-2.5 py-2 rounded-lg border cursor-pointer" style={{ background: 'var(--warn-bg)', borderColor: 'var(--warn)', color: 'var(--warn)' }}>
                Hard
              </button>
              <button type="button" onClick={() => grade(4)} className="text-xs font-semibold px-3 py-2 rounded-lg cursor-pointer" style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}>
                Good
              </button>
              <button type="button" onClick={() => grade(5)} className="text-xs font-medium px-2.5 py-2 rounded-lg border cursor-pointer" style={{ background: 'var(--ok-bg)', borderColor: 'var(--ok)', color: 'var(--ok)' }}>
                Easy
              </button>
            </div>
          </div>
        </>
      )}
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
