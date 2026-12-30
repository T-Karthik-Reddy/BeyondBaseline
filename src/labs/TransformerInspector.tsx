import React, { useMemo, useState } from 'react';

function hashVec(token: string, dim: number, seed: number): number[] {
  let h = seed >>> 0;
  for (let i = 0; i < token.length; i += 1) {
    h = Math.imul(h ^ token.charCodeAt(i), 16777619) >>> 0;
  }
  const vec: number[] = [];
  for (let d = 0; d < dim; d += 1) {
    h = Math.imul(h ^ (d + 17), 2246822519) >>> 0;
    vec.push(((h & 0xffff) / 32768) - 1);
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map((v) => v / norm);
}

function posEncoding(pos: number, dim: number): number[] {
  return Array.from({ length: dim }, (_, i) => {
    const freq = 1 / 10000 ** ((2 * Math.floor(i / 2)) / dim);
    return i % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq);
  });
}

function matVec(mat: number[][], v: number[]): number[] {
  return mat.map((row) => row.reduce((s, val, i) => s + val * v[i], 0));
}

function makeProj(dim: number, seed: number): number[][] {
  return Array.from({ length: dim }, (_, r) => hashVec(`proj_${seed}_${r}`, dim, seed));
}

function softmax(vals: number[]): number[] {
  const m = Math.max(...vals);
  const ex = vals.map((v) => (Number.isFinite(v) ? Math.exp(v - m) : 0));
  const sum = ex.reduce((a, b) => a + b, 0) || 1;
  return ex.map((e) => e / sum);
}

export const TransformerInspector: React.FC = () => {
  const [text, setText] = useState('The cat sat on the mat');
  const [causal, setCausal] = useState(true);
  const [layers, setLayers] = useState(12);
  const [heads, setHeads] = useState(12);
  const [headDim, setHeadDim] = useState(64);
  const [seqLen, setSeqLen] = useState(4096);
  const [bytesPerElem, setBytesPerElem] = useState(2);

  const dim = 8;

  const { tokens, weights, peMatrix } = useMemo(() => {
    const toks = text
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 12);
    if (toks.length === 0) return { tokens: [], weights: [], peMatrix: [] };

    const Wq = makeProj(dim, 11);
    const Wk = makeProj(dim, 29);

    const pe = toks.map((_, pos) => posEncoding(pos, dim));
    const embs = toks.map((t, pos) => {
      const e = hashVec(t.toLowerCase(), dim, 7);
      return e.map((v, i) => v + 0.35 * pe[pos][i]);
    });

    const Q = embs.map((e) => matVec(Wq, e));
    const K = embs.map((e) => matVec(Wk, e));
    const scale = 1 / Math.sqrt(dim);

    const attn = Q.map((q, i) => {
      const raw = K.map((k, j) => {
        if (causal && j > i) return -Infinity;
        return q.reduce((s, val, d) => s + val * k[d], 0) * scale;
      });
      return softmax(raw);
    });

    return { tokens: toks, weights: attn, peMatrix: pe };
  }, [text, causal]);

  // Exact KV cache formula: 2 (K & V) * layers * heads * headDim * seqLen * bytes
  const kvBytes = 2 * layers * heads * headDim * seqLen * bytesPerElem;
  const kvMb = kvBytes / (1024 * 1024);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex-1 min-w-[240px] space-y-1 text-xs">
            <span className="font-semibold">Input Text (max 12 whitespace tokens)</span>
            <input
              id="tr-input-text"
              name="tr-input-text"
              type="text"
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border text-xs font-mono"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            />
          </label>
          <label className="flex items-center gap-2 text-xs font-medium cursor-pointer pt-4">
            <input id="tr-causal" name="tr-causal" type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} />
            Causal Mask (autoregressive)
          </label>
        </div>

        <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
          Honest scope: this uses a tiny deterministic 8-dim projection (untrained random-hash embeddings) to demonstrate exact positional encoding, Q·Kᵀ/√d scaling, causal masking, and KV-cache math — not pretrained language quality.
        </p>

        <div className="flex flex-wrap gap-1.5">
          {tokens.map((tok, i) => (
            <span key={`${tok}-${i}`} className="text-xs font-mono px-2 py-1 rounded border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <span className="opacity-50 mr-1">{i}</span>
              {tok}
            </span>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Attention Heatmap */}
        <div className="rounded-xl border p-4 space-y-2 overflow-x-auto" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h3 className="text-xs font-semibold">Self-Attention Weights ({causal ? 'Causal' : 'Bidirectional'})</h3>
          {tokens.length === 0 ? (
            <p className="text-xs" style={{ color: 'var(--muted)' }}>Enter at least one word above.</p>
          ) : (
            <table className="text-[11px] font-mono border-collapse">
              <thead>
                <tr>
                  <th className="p-1" />
                  {tokens.map((t, j) => (
                    <th key={j} className="p-1 text-center max-w-[54px] truncate font-normal" style={{ color: 'var(--muted)' }}>
                      {t.slice(0, 5)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {weights.map((row, i) => (
                  <tr key={i}>
                    <th className="pr-2 text-right font-normal" style={{ color: 'var(--muted)' }}>
                      {tokens[i].slice(0, 7)}
                    </th>
                    {row.map((w, j) => (
                      <td
                        key={j}
                        title={`${tokens[i]} → ${tokens[j]}: ${(w * 100).toFixed(1)}%`}
                        className="w-10 h-8 text-center border"
                        style={{
                          borderColor: 'var(--border)',
                          background: `color-mix(in srgb, var(--accent) ${Math.round(w * 92)}%, transparent)`,
                          color: w > 0.62 ? 'var(--accent-text)' : 'var(--text)',
                        }}
                      >
                        {w.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        {/* Sinusoidal Positional Encoding */}
        <div className="rounded-xl border p-4 space-y-2 overflow-x-auto" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h3 className="text-xs font-semibold">Sinusoidal Positional Encoding (pos × dim)</h3>
          <div className="space-y-1">
            {peMatrix.map((row, pos) => (
              <div key={pos} className="flex items-center gap-1 text-[10px] font-mono">
                <span className="w-6 text-right opacity-60">{pos}</span>
                {row.map((v, d) => {
                  const pct = Math.round(Math.abs(v) * 85);
                  return (
                    <div
                      key={d}
                      title={`pos=${pos}, dim=${d}: ${v.toFixed(3)}`}
                      className="h-5 flex-1 rounded-sm"
                      style={{
                        background:
                          v >= 0
                            ? `color-mix(in srgb, var(--accent) ${pct}%, var(--surface-2))`
                            : `color-mix(in srgb, var(--warn) ${pct}%, var(--surface-2))`,
                      }}
                    />
                  );
                })}
              </div>
            ))}
          </div>
          <p className="text-[11px]" style={{ color: 'var(--muted)' }}>Teal = positive, amber = negative across sin/cos pairs.</p>
        </div>
      </div>

      {/* KV-Cache Memory Calculator */}
      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold">KV-Cache Memory Footprint (Exact Formula)</h3>
          <span className="text-sm font-mono font-bold" style={{ color: 'var(--accent)' }}>
            {kvMb >= 1024 ? `${(kvMb / 1024).toFixed(2)} GB` : `${kvMb.toFixed(1)} MB`} / request
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
          <label className="space-y-1">
            <span>Layers</span>
            <input id="kv-layers" name="kv-layers" type="number" min={1} max={128} value={layers} onChange={(e) => setLayers(Math.max(1, Number(e.target.value) || 1))} className="w-full px-2 py-1.5 rounded border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
          <label className="space-y-1">
            <span>KV Heads</span>
            <input id="kv-heads" name="kv-heads" type="number" min={1} max={128} value={heads} onChange={(e) => setHeads(Math.max(1, Number(e.target.value) || 1))} className="w-full px-2 py-1.5 rounded border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
          <label className="space-y-1">
            <span>Head Dim</span>
            <input id="kv-dim" name="kv-dim" type="number" min={16} max={256} step={16} value={headDim} onChange={(e) => setHeadDim(Math.max(16, Number(e.target.value) || 64))} className="w-full px-2 py-1.5 rounded border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
          <label className="space-y-1">
            <span>Seq Len</span>
            <input id="kv-seq" name="kv-seq" type="number" min={64} max={131072} step={64} value={seqLen} onChange={(e) => setSeqLen(Math.max(64, Number(e.target.value) || 512))} className="w-full px-2 py-1.5 rounded border font-mono" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }} />
          </label>
          <label className="space-y-1">
            <span>Precision</span>
            <select id="kv-prec" name="kv-prec" value={bytesPerElem} onChange={(e) => setBytesPerElem(Number(e.target.value))} className="w-full px-2 py-1.5 rounded border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value={2}>FP16 / BF16 (2 B)</option>
              <option value={1}>FP8 / INT8 (1 B)</option>
              <option value={4}>FP32 (4 B)</option>
            </select>
          </label>
        </div>
        <p className="text-[11px] font-mono" style={{ color: 'var(--muted)' }}>
          2 (K &amp; V) × {layers} layers × {heads} KV heads × {headDim} dim × {seqLen.toLocaleString()} tokens × {bytesPerElem} B = {kvBytes.toLocaleString()} bytes
        </p>
      </div>
    </div>
  );
};
