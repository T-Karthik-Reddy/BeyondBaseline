import React, { useEffect, useState } from 'react';
import { CheckCircle2, Clock, Pause, Play, RotateCcw, Shuffle, XCircle } from 'lucide-react';

interface TriageDrill {
  id: string;
  title: string;
  category: string;
  prompt: string;
  artifact: React.ReactNode;
  options: { id: string; label: string }[];
  correctId: string;
  explanation: string;
  nextCheck: string;
}

const DRILLS: TriageDrill[] = [
  {
    id: 'diverging-loss',
    title: 'Training Loss Spikes to NaN',
    category: 'Optimization',
    prompt: 'Epoch 1 loss drops normally, then explodes to 14.8 and NaN on step 18. Most likely root cause?',
    artifact: (
      <svg viewBox="0 0 340 132" className="w-full max-w-[420px] mx-auto block" role="img" aria-label="Loss curve dropping briefly then exploding to 14.8 and overflowing to NaN on step 18">
        <line x1="44" y1="100" x2="318" y2="100" stroke="var(--border-strong)" strokeWidth="1" />
        <line x1="44" y1="16" x2="44" y2="100" stroke="var(--border-strong)" strokeWidth="1" />
        <text x="38" y="21" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">15</text>
        <text x="38" y="61" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">7.5</text>
        <text x="38" y="102" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">0</text>
        <polyline fill="none" stroke="var(--danger)" strokeWidth="2.2" points="48,54 70,66 92,76 114,80 136,74 156,56 174,34 188,17" />
        <circle cx="188" cy="17" r="3" fill="var(--danger)" />
        <line x1="196" y1="16" x2="196" y2="100" stroke="var(--danger)" strokeWidth="1.2" strokeDasharray="3 3" />
        <text x="204" y="24" fontSize="12" fill="var(--danger)" fontWeight="700">14.8 → NaN</text>
        <text x="204" y="40" fontSize="12" fill="var(--muted)">Step 18 overflow</text>
        <text x="181" y="122" fontSize="12" fill="var(--muted)" textAnchor="middle">Training Steps (1 → 18)</text>
      </svg>
    ),
    options: [
      { id: 'lr-high', label: 'Learning rate too high or unclipped gradients causing divergence' },
      { id: 'too-much-l2', label: 'L2 regularization is slightly too strong (0.001)' },
      { id: 'batch-small', label: 'Validation batch size is too large' },
    ],
    correctId: 'lr-high',
    explanation: 'A smooth initial drop followed by sudden exponential blow-up to NaN is classic gradient/step-size instability (LR too high, missing gradient clipping, or unstable exp/log).',
    nextCheck: 'Log gradient norms per step and test dropping LR by 10x with gradient norm clipping enabled.',
  },
  {
    id: 'causal-leak',
    title: 'Validation Loss Suspiciously Low (0.04)',
    category: 'Transformers',
    prompt: 'Inspect this 4×4 autoregressive decoder attention matrix. What bug is hiding in the upper triangle?',
    artifact: (
      <div className="grid grid-cols-4 gap-1 font-mono text-xs max-w-[240px]">
        {[
          [0.42, 0.31, 0.15, 0.12],
          [0.28, 0.36, 0.21, 0.15],
          [0.22, 0.24, 0.33, 0.21],
          [0.19, 0.21, 0.25, 0.35],
        ].map((row, i) =>
          row.map((v, j) => (
            <div
              key={`${i}-${j}`}
              className="py-1.5 text-center rounded border"
              style={{
                borderColor: j > i ? 'var(--danger)' : 'var(--border)',
                background: j > i ? 'var(--danger-bg)' : 'var(--surface-2)',
                color: j > i ? 'var(--danger)' : 'var(--text)',
                fontWeight: j > i ? 700 : 500,
              }}
            >
              {v.toFixed(2)}
            </div>
          ))
        )}
      </div>
    ),
    options: [
      { id: 'no-causal-mask', label: 'Causal mask missing or applied after softmax — future tokens leak backward' },
      { id: 'bad-lr', label: 'Adam beta2 should be 0.9 instead of 0.999' },
      { id: 'norm-axis', label: 'LayerNorm epsilon is 1e-5 instead of 1e-6' },
    ],
    correctId: 'no-causal-mask',
    explanation: 'In an autoregressive decoder, every upper-triangular cell (j > i) must be strictly 0.00. Non-zero weights mean position i is attending to future target tokens.',
    nextCheck: 'Run a perturbation invariance test: modify K[t+1:] and V[t+1:] and assert output[t] stays identical.',
  },
  {
    id: 'memory-climb',
    title: 'Worker RAM Climbs Linearly Over Requests',
    category: 'RAG / Serving',
    prompt: 'After 10k unique queries, RSS memory triples with zero traffic growth. Which root cause fits this trace?',
    artifact: (
      <svg viewBox="0 0 320 130" className="w-full max-w-[400px] mx-auto block" role="img" aria-label="Memory chart rising steadily over unique requests">
        <line x1="42" y1="100" x2="300" y2="100" stroke="var(--border-strong)" strokeWidth="1" />
        <line x1="42" y1="12" x2="42" y2="100" stroke="var(--border-strong)" strokeWidth="1" />
        <text x="36" y="18" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">3x</text>
        <text x="36" y="58" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">2x</text>
        <text x="36" y="102" fontSize="12" fill="var(--muted)" textAnchor="end" className="font-mono">1x</text>
        <polyline fill="none" stroke="var(--warn)" strokeWidth="2.5" points="46,88 94,74 144,58 194,44 244,30 294,16" />
        <text x="242" y="24" fontSize="12" fill="var(--warn)" fontWeight="700">OOM risk</text>
        <text x="171" y="120" fontSize="12" fill="var(--muted)" textAnchor="middle">Unique Queries Served (0 → 10k)</text>
      </svg>
    ),
    options: [
      { id: 'unbounded-cache', label: 'Unbounded in-memory dict cache or retained autograd tensors with no eviction' },
      { id: 'precision', label: 'Using float32 instead of float64 embeddings' },
      { id: 'seed', label: 'Missing random seed on the request router' },
    ],
    correctId: 'unbounded-cache',
    explanation: 'Monotonic RSS growth proportional to unique requests indicates unbounded caching or retaining references (like tensor graphs with grad) across requests.',
    nextCheck: 'Send 500 unique queries in a test harness and assert len(cache) <= max_size and oldest keys evict.',
  },
  {
    id: 'accuracy-trap',
    title: '98.1% Accuracy, Zero Fraud Caught',
    category: 'Evaluation',
    prompt: 'A fraud model reports 98.1% accuracy on a dataset with 1.9% fraud. Confusion matrix: TN=981, FP=0, FN=19, TP=0. Root cause?',
    artifact: (
      <div className="grid grid-cols-2 gap-1.5 font-mono text-xs max-w-[230px]">
        <div className="p-2 rounded border text-center" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>TN: 981</div>
        <div className="p-2 rounded border text-center" style={{ borderColor: 'var(--border)', background: 'var(--surface-2)' }}>FP: 0</div>
        <div className="p-2 rounded border text-center font-bold" style={{ borderColor: 'var(--danger)', background: 'var(--danger-bg)', color: 'var(--danger)' }}>FN: 19</div>
        <div className="p-2 rounded border text-center font-bold" style={{ borderColor: 'var(--danger)', background: 'var(--danger-bg)', color: 'var(--danger)' }}>TP: 0</div>
      </div>
    ),
    options: [
      { id: 'wrong-metric', label: 'Wrong metric (accuracy) + conservative threshold predicting all zeros on imbalanced classes' },
      { id: 'under-norm', label: 'Embeddings are missing L2 normalization' },
      { id: 'duplicate-users', label: 'Duplicate user IDs leaked between train and test' },
    ],
    correctId: 'wrong-metric',
    explanation: 'Predicting the majority class always yields 98.1% accuracy while Recall = 0.0 and F1 = 0.0. Always track PR-AUC, F1, Recall, and alert-rate caps on skewed labels.',
    nextCheck: 'Switch evaluation to PR-AUC and tune decision threshold on a stratified validation split.',
  },
  {
    id: 'psi-zero',
    title: 'Drift Monitor Reports PSI ≈ 0.00 After Feature Shift',
    category: 'MLOps',
    prompt: 'Input feature mean jumped from 0.0 to +4.2 in production, yet your monitor reports PSI = 0.002. Most likely bug?',
    artifact: (
      <div className="flex items-end gap-2 h-20 px-2 max-w-[280px]">
        {[12, 18, 22, 18, 12].map((h, i) => (
          <div key={i} className="flex-1 flex flex-col items-center gap-0.5">
            <div className="w-full flex gap-0.5 items-end h-14">
              <div className="flex-1 rounded-t" style={{ height: `${h * 2}px`, background: 'var(--accent)' }} />
              <div className="flex-1 rounded-t" style={{ height: `${h * 2}px`, background: 'var(--warn)' }} />
            </div>
            <span className="text-xs font-mono" style={{ color: 'var(--muted)' }}>Q{i + 1}</span>
          </div>
        ))}
      </div>
    ),
    options: [
      { id: 'recompute-bins', label: 'Quantile bin edges are recomputed on the new batch instead of using fixed baseline bins' },
      { id: 'too-many-trees', label: 'Model tree depth is too shallow' },
      { id: 'bpe-tie', label: 'BPE tokenizer tie-breaking is unstable' },
    ],
    correctId: 'recompute-bins',
    explanation: 'Recomputing quantile bins on the shifted batch forces ~20% of rows into every bin again, making actual and baseline histograms look identical and collapsing PSI toward zero.',
    nextCheck: 'Persist baseline bin edges at training time and assert shifted N(4, 1) data produces PSI > 0.25.',
  },
  {
    id: 'accum-step',
    title: 'Accumulated Training Oscillates Wildly',
    category: 'Deep Learning',
    prompt: 'Moving from batch_size=32 to batch_size=8 with accum_steps=4 makes loss oscillate wildly despite identical total batch size. Likely bug?',
    artifact: (
      <div className="font-mono text-xs p-2.5 rounded-lg border max-w-[340px]" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
        grad_sum = sum(grads_k for k in range(4))<br />
        <span style={{ color: 'var(--danger)' }}>params -= lr * grad_sum  # missing / 4</span>
      </div>
    ),
    options: [
      { id: 'unscaled-accum', label: 'Accumulated gradients are summed instead of averaged (effective LR multiplied by 4x)' },
      { id: 'shuffled', label: 'DataLoader shuffle was enabled during training' },
      { id: 'weight-decay', label: 'Bias terms were excluded from L2 regularization' },
    ],
    correctId: 'unscaled-accum',
    explanation: 'Because cross-entropy averages over each microbatch, summing K microbatch gradients scales the gradient magnitude by K—multiplying the effective learning rate by K.',
    nextCheck: 'Compare 1 step with (accum=4, B=8) against 1 full step (accum=1, B=32) with dropout disabled.',
  },
  {
    id: 'duplicate-entity',
    title: 'Offline AUC 0.96, New-User AUC 0.69',
    category: 'Data Leakage',
    prompt: 'Random row split produces 0.96 AUC, but new users in shadow traffic score 0.69. Inspect the split IDs:',
    artifact: (
      <div className="font-mono text-xs p-2.5 rounded-lg border space-y-1 max-w-[340px]" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
        <div>train user_ids: [&apos;u_04&apos;, &apos;u_11&apos;, <span style={{ color: 'var(--danger)', fontWeight: 700 }}>&apos;u_07&apos;</span>, &apos;u_19&apos;]</div>
        <div>test  user_ids: [&apos;u_02&apos;, <span style={{ color: 'var(--danger)', fontWeight: 700 }}>&apos;u_07&apos;</span>, &apos;u_28&apos;]</div>
      </div>
    ),
    options: [
      { id: 'entity-overlap', label: 'Duplicate entities (user_id) appear in both train and test splits' },
      { id: 'low-eps', label: 'Softmax temperature is set too high' },
      { id: 'int8', label: 'INT8 quantization distorted the class balance' },
    ],
    correctId: 'entity-overlap',
    explanation: 'Multi-row event tables must be grouped by entity before splitting; otherwise the model memorizes users seen in training.',
    nextCheck: 'Assert set(train.user_id).isdisjoint(set(test.user_id)) in CI.',
  },
  {
    id: 'silent-broadcast',
    title: 'Vector Loss Suddenly Returns (N, N) Matrix',
    category: 'NumPy Bugs',
    prompt: 'Computing per-sample residuals silently expands memory 1000× without throwing an error:',
    artifact: (
      <div className="font-mono text-xs p-2.5 rounded-lg border max-w-[340px]" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
        y_pred.shape == (128, 1)<br />
        y_true.shape == (128,)<br />
        <span style={{ color: 'var(--danger)' }}>(y_pred - y_true).shape == (128, 128)</span>
      </div>
    ),
    options: [
      { id: 'broadcast', label: 'Silent NumPy broadcasting of (N, 1) minus (N,) into an (N, N) outer matrix' },
      { id: 'underflow', label: 'float64 underflow during subtraction' },
      { id: 'shuffle-bug', label: 'RNG seed was not passed to np.mean' },
    ],
    correctId: 'broadcast',
    explanation: 'NumPy right-aligns shapes: (N, 1) and (1, N) silently broadcast to (N, N), averaging completely unrelated pairs.',
    nextCheck: 'Assert y_pred.shape == y_true.shape before computing elementwise residuals.',
  },
  {
    id: 'dropped-metadata',
    title: 'RAG Tenant Filter Returns Zero Results',
    category: 'RAG / Serving',
    prompt: 'After switching text splitters, unfiltered search works but filtering by section="security" returns []. Chunk sample:',
    artifact: (
      <div className="font-mono text-xs p-2.5 rounded-lg border max-w-[340px]" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
        {`{"text": "Rotate keys hourly...", `}<span style={{ color: 'var(--danger)', fontWeight: 700 }}>{`"metadata": {}`}</span>{`}`}
      </div>
    ),
    options: [
      { id: 'meta-drop', label: 'Document chunker discarded metadata needed for downstream RBAC/section filters' },
      { id: 'norm-miss', label: 'Embeddings are missing cosine scaling' },
      { id: 'k-too-small', label: 'RRF constant k=60 is too large' },
    ],
    correctId: 'meta-drop',
    explanation: 'Empty metadata dicts silently fail equality checks in downstream filters while smoke tests without filters still pass.',
    nextCheck: 'Add a unit test asserting every emitted chunk retains doc_id, section, and version.',
  },
  {
    id: 'bpe-order',
    title: 'BPE encode() Produces Different Tokens Than train_bpe()',
    category: 'Tokenization',
    prompt: 'Round-trip decode(encode(text)) works, yet token IDs disagree with the reference vocabulary on repeated text.',
    artifact: (
      <div className="font-mono text-xs p-2.5 rounded-lg border max-w-[360px]" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
        <span style={{ color: 'var(--danger)' }}>while most_frequent_pair(ids): merge(ids, pair)</span><br />
        # ignores learned merge priority order!
      </div>
    ),
    options: [
      { id: 'merge-order', label: 'Encoding merged by local text frequency instead of applying learned merges in exact order' },
      { id: 'utf8', label: 'UTF-8 decoding used errors="replace"' },
      { id: 'id-start', label: 'New token IDs started at 256' },
    ],
    correctId: 'merge-order',
    explanation: 'During encoding, merges must be applied strictly in the order they were learned during training (lowest merge rank first).',
    nextCheck: 'Compare encode() output token IDs directly against the reference merge table.',
  },
];

const TRIAGE_STORAGE_KEY = 'bb-triage-done-v1';

function loadDoneIds(): string[] {
  try {
    const raw = localStorage.getItem(TRIAGE_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

export const TriageDrills: React.FC = () => {
  const [idx, setIdx] = useState(0);
  const [secondsLeft, setSecondsLeft] = useState(60);
  const [running, setRunning] = useState(false);
  const [selected, setSelected] = useState('');
  const [submitted, setSubmitted] = useState(false);
  const [stats, setStats] = useState({ correct: 0, answered: 0 });
  const [completedIds, setCompletedIds] = useState<string[]>(loadDoneIds);

  const drill = DRILLS[idx];

  useEffect(() => {
    if (!running || submitted) return;
    if (secondsLeft <= 0) {
      setRunning(false);
      setSubmitted(true);
      setStats((s) => ({ correct: s.correct, answered: s.answered + 1 }));
      return;
    }
    const id = window.setTimeout(() => setSecondsLeft((t) => t - 1), 1000);
    return () => window.clearTimeout(id);
  }, [running, secondsLeft, submitted]);

  const loadDrill = (nextIdx: number) => {
    setIdx(nextIdx % DRILLS.length);
    setSelected('');
    setSubmitted(false);
    setSecondsLeft(60);
    setRunning(false);
  };

  const handleSubmit = () => {
    if (!selected || submitted) return;
    setRunning(false);
    setSubmitted(true);
    const ok = selected === drill.correctId;
    setStats((s) => ({
      correct: s.correct + (ok ? 1 : 0),
      answered: s.answered + 1,
    }));
    if (ok && !completedIds.includes(drill.id)) {
      const next = [...completedIds, drill.id];
      setCompletedIds(next);
      try {
        localStorage.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore quota errors
      }
    }
  };

  const isCorrect = submitted && selected === drill.correctId;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border p-3.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <span className="font-semibold">Triage scenario {idx + 1} / {DRILLS.length}</span>
          <span className="px-2 py-0.5 rounded font-semibold" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
            {drill.category}
          </span>
          <span className="font-mono" style={{ color: 'var(--muted)' }}>
            Session: {stats.correct}/{stats.answered} · Mastered: {completedIds.length}/{DRILLS.length}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span
            className="text-xs font-mono font-bold px-2.5 py-1 rounded-lg flex items-center gap-1"
            style={{
              background: secondsLeft <= 15 ? 'var(--danger-bg)' : 'var(--surface-2)',
              color: secondsLeft <= 15 ? 'var(--danger)' : 'var(--text)',
            }}
          >
            <Clock size={13} /> {secondsLeft}s
          </span>
          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            disabled={submitted}
            className="text-xs font-medium px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer disabled:opacity-40"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          >
            {running ? <Pause size={12} /> : <Play size={12} />} {running ? 'Pause' : 'Start Timer'}
          </button>
          <button
            type="button"
            onClick={() => loadDrill(Math.floor(Math.random() * DRILLS.length))}
            className="text-xs px-2.5 py-1 rounded-lg border flex items-center gap-1 cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            aria-label="Random triage drill"
          >
            <Shuffle size={12} />
          </button>
          <button
            type="button"
            onClick={() => loadDrill(idx)}
            className="text-xs px-2 py-1 rounded-lg border cursor-pointer"
            style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}
            aria-label="Reset drill timer"
          >
            <RotateCcw size={12} />
          </button>
        </div>
      </div>

      <div className="rounded-xl border p-5 space-y-4" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="space-y-1">
          <h2 className="text-base font-bold">{drill.title}</h2>
          <p className="text-xs" style={{ color: 'var(--muted)' }}>{drill.prompt}</p>
        </div>

        <div className="p-4 rounded-xl border flex items-center justify-center" style={{ background: 'var(--bg)', borderColor: 'var(--border)' }}>
          {drill.artifact}
        </div>

        <div className="space-y-2">
          {drill.options.map((opt) => (
            <label
              key={opt.id}
              className="flex items-start gap-2.5 p-3 rounded-lg border text-xs cursor-pointer"
              style={{
                background: selected === opt.id ? 'var(--accent-soft)' : 'var(--surface-2)',
                borderColor: submitted
                  ? opt.id === drill.correctId
                    ? 'var(--ok)'
                    : selected === opt.id
                    ? 'var(--danger)'
                    : 'var(--border)'
                  : selected === opt.id
                  ? 'var(--accent)'
                  : 'var(--border)',
              }}
            >
              <input
                id={`triage-${drill.id}-${opt.id}`}
                name={`triage-${drill.id}`}
                type="radio"
                disabled={submitted}
                checked={selected === opt.id}
                onChange={() => setSelected(opt.id)}
                className="mt-0.5"
              />
              <span>{opt.label}</span>
            </label>
          ))}
        </div>

        <div className="flex flex-wrap gap-2">
          {!submitted ? (
            <button
              type="button"
              disabled={!selected}
              onClick={handleSubmit}
              className="text-xs font-semibold px-4 py-2 rounded-lg cursor-pointer disabled:opacity-40"
              style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
            >
              Check Diagnosis
            </button>
          ) : (
            <button
              type="button"
              onClick={() => loadDrill(idx + 1)}
              className="text-xs font-semibold px-4 py-2 rounded-lg cursor-pointer"
              style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
            >
              Next Drill
            </button>
          )}
        </div>

        {submitted && (
          <div
            className="rounded-xl border p-3.5 text-xs space-y-1"
            style={{
              background: isCorrect ? 'var(--ok-bg)' : 'var(--danger-bg)',
              borderColor: isCorrect ? 'var(--ok)' : 'var(--danger)',
            }}
          >
            <div className="font-bold flex items-center gap-1.5" style={{ color: isCorrect ? 'var(--ok)' : 'var(--danger)' }}>
              {isCorrect ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
              {isCorrect ? 'Correct Root Cause!' : 'Review this failure signature'}
            </div>
            <p>{drill.explanation}</p>
            <p className="font-mono text-xs pt-1" style={{ color: 'var(--muted)' }}>
              Next diagnostic check: {drill.nextCheck}
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
