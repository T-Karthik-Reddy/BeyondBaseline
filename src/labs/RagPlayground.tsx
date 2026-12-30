import React, { useMemo, useState } from 'react';
import { Upload } from 'lucide-react';

interface CorpusDoc {
  id: string;
  section: string;
  text: string;
}

const DEFAULT_DOCS: CorpusDoc[] = [
  {
    id: 'sec-1',
    section: 'security',
    text: 'Workspaces enforce tenant isolation using scoped tokens rotated every hour. Never cache Authorization headers inside a browser service worker.',
  },
  {
    id: 'ml-1',
    section: 'ml-ops',
    text: 'Fit scalers and imputers strictly on the training split after partitioning by user ID or timestamp. Fitting before splitting causes silent preprocessing leakage.',
  },
  {
    id: 'rag-1',
    section: 'rag',
    text: 'BM25 lexical scoring captures exact identifiers and rare acronyms. Dense cosine similarity captures paraphrasing. Reciprocal Rank Fusion combines both rankings without score scaling issues.',
  },
  {
    id: 'rag-2',
    section: 'rag',
    text: 'Always preserve document ID, section, and version metadata during text chunking so downstream access-control and recency filters stay accurate.',
  },
  {
    id: 'agent-1',
    section: 'agents',
    text: 'Every tool-calling agent needs a hard step budget, honest error propagation from failed tools, and a loop guard that blocks repeated identical tool calls.',
  },
];

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9_]+/g) || [];
}

function chunkDocs(docs: CorpusDoc[], chunkSize: number, overlap: number) {
  const step = Math.max(10, chunkSize - overlap);
  const chunks: { id: string; docId: string; section: string; text: string; tokens: string[] }[] = [];
  for (const d of docs) {
    let idx = 0;
    for (let start = 0; start < d.text.length; start += step) {
      const piece = d.text.slice(start, start + chunkSize).trim();
      if (!piece) continue;
      chunks.push({ id: `${d.id}#${idx}`, docId: d.id, section: d.section, text: piece, tokens: tokenize(piece) });
      idx += 1;
      if (start + chunkSize >= d.text.length) break;
    }
  }
  return chunks;
}

function bm25(chunks: ReturnType<typeof chunkDocs>, qTokens: string[], k1 = 1.5, b = 0.75): number[] {
  const n = chunks.length;
  if (n === 0 || qTokens.length === 0) return chunks.map(() => 0);
  const avgdl = chunks.reduce((s, c) => s + c.tokens.length, 0) / n || 1;
  const df = new Map<string, number>();
  for (const c of chunks) {
    for (const t of new Set(c.tokens)) df.set(t, (df.get(t) || 0) + 1);
  }
  return chunks.map((c) => {
    const tf = new Map<string, number>();
    for (const t of c.tokens) tf.set(t, (tf.get(t) || 0) + 1);
    const norm = k1 * (1 - b + b * (c.tokens.length / avgdl));
    let score = 0;
    for (const q of qTokens) {
      const f = tf.get(q) || 0;
      if (f === 0) continue;
      const d = df.get(q) || 0;
      const idf = Math.log((n - d + 0.5) / (d + 0.5) + 1);
      score += idf * ((f * (k1 + 1)) / (f + norm));
    }
    return score;
  });
}

function tfidfCosine(chunks: ReturnType<typeof chunkDocs>, qTokens: string[]): number[] {
  const n = chunks.length;
  if (n === 0 || qTokens.length === 0) return chunks.map(() => 0);
  const df = new Map<string, number>();
  for (const c of chunks) {
    for (const t of new Set(c.tokens)) df.set(t, (df.get(t) || 0) + 1);
  }
  const vec = (toks: string[]) => {
    const m = new Map<string, number>();
    for (const t of toks) m.set(t, (m.get(t) || 0) + 1);
    let normSq = 0;
    for (const [t, f] of m) {
      const w = (1 + Math.log(f)) * Math.log(1 + n / ((df.get(t) || 0) + 1));
      m.set(t, w);
      normSq += w * w;
    }
    return { m, norm: Math.sqrt(normSq) || 1 };
  };
  const qv = vec(qTokens);
  return chunks.map((c) => {
    const cv = vec(c.tokens);
    let dot = 0;
    for (const [t, w] of qv.m) {
      const cw = cv.m.get(t);
      if (cw) dot += w * cw;
    }
    return dot / (qv.norm * cv.norm);
  });
}

export const RagPlayground: React.FC = () => {
  const [docs, setDocs] = useState<CorpusDoc[]>(DEFAULT_DOCS);
  const [query, setQuery] = useState('how to combine BM25 and cosine similarity without scaling issues');
  const [mode, setMode] = useState<'hybrid' | 'bm25' | 'tfidf'>('hybrid');
  const [section, setSection] = useState<string>('all');
  const [chunkSize, setChunkSize] = useState(110);
  const [overlap, setOverlap] = useState(20);
  const [topK, setTopK] = useState(3);
  const [customText, setCustomText] = useState('');

  const sections = useMemo(() => ['all', ...new Set(docs.map((d) => d.section))], [docs]);

  const results = useMemo(() => {
    const allChunks = chunkDocs(docs, chunkSize, overlap);
    const pool = section === 'all' ? allChunks : allChunks.filter((c) => c.section === section);
    const qTokens = tokenize(query);
    const sBm25 = bm25(pool, qTokens);
    const sTfidf = tfidfCosine(pool, qTokens);

    const rankBy = (scores: number[]) =>
      scores
        .map((s, i) => ({ s, i }))
        .sort((a, b) => b.s - a.s)
        .map((x) => x.i);

    const bmOrder = rankBy(sBm25);
    const tfOrder = rankBy(sTfidf);
    const rrf = new Array<number>(pool.length).fill(0);
    bmOrder.forEach((idx, r) => {
      rrf[idx] += 1 / (60 + r + 1);
    });
    tfOrder.forEach((idx, r) => {
      rrf[idx] += 1 / (60 + r + 1);
    });

    const active = mode === 'bm25' ? sBm25 : mode === 'tfidf' ? sTfidf : rrf;
    return {
      totalChunks: allChunks.length,
      filteredChunks: pool.length,
      qSet: new Set(qTokens),
      hits: pool
        .map((c, i) => ({ ...c, score: active[i], bm25: sBm25[i], tfidf: sTfidf[i] }))
        .sort((a, b) => b.score - a.score)
        .slice(0, topK),
    };
  }, [docs, chunkSize, overlap, section, query, mode, topK]);

  const addCustomDoc = () => {
    const trimmed = customText.trim();
    if (!trimmed) return;
    setDocs((prev) => [...prev, { id: `custom-${prev.length + 1}`, section: 'custom', text: trimmed }]);
    setCustomText('');
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
        <div className="flex flex-wrap gap-3 items-end">
          <label className="flex-1 min-w-[240px] space-y-1 text-xs">
            <span className="font-semibold block">Query</span>
            <input
              id="rag-query"
              name="rag-query"
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border text-xs"
              style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
            />
          </label>
          <label className="space-y-1 text-xs">
            <span className="font-medium block">Retriever</span>
            <select id="rag-mode" name="rag-mode" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)} className="px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <option value="hybrid">Hybrid (RRF)</option>
              <option value="bm25">BM25 Lexical</option>
              <option value="tfidf">TF-IDF Cosine</option>
            </select>
          </label>
          <label className="space-y-1 text-xs">
            <span className="font-medium block">Section Filter</span>
            <select id="rag-section" name="rag-section" value={section} onChange={(e) => setSection(e.target.value)} className="px-2.5 py-2 rounded-lg border" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              {sections.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <label className="space-y-1">
            <div className="flex justify-between"><span>Chunk Size (chars)</span><span className="font-mono font-semibold">{chunkSize}</span></div>
            <input id="rag-chunk" name="rag-chunk" type="range" min={50} max={240} step={10} value={chunkSize} onChange={(e) => setChunkSize(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between"><span>Overlap (chars)</span><span className="font-mono font-semibold">{overlap}</span></div>
            <input id="rag-overlap" name="rag-overlap" type="range" min={0} max={60} step={5} value={overlap} onChange={(e) => setOverlap(Number(e.target.value))} className="w-full" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between"><span>Top-K</span><span className="font-mono font-semibold">{topK}</span></div>
            <input id="rag-topk" name="rag-topk" type="range" min={1} max={6} step={1} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="w-full" />
          </label>
        </div>

        <p className="text-[11px]" style={{ color: 'var(--muted)' }}>
          Honest scope: uses real in-browser BM25 + TF-IDF cosine vectors and Reciprocal Rank Fusion (no external embedding APIs or LLMs, 100% offline).
          Indexed {results.totalChunks} chunks ({results.filteredChunks} after filter).
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 space-y-2.5">
          {results.hits.map((hit, rank) => (
            <div key={hit.id} className="rounded-xl border p-3.5 space-y-1.5" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-mono font-bold">
                  #{rank + 1} · {hit.id}
                  <span className="ml-2 px-1.5 py-0.5 rounded font-sans font-semibold" style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}>
                    {hit.section}
                  </span>
                </span>
                <span className="font-mono" style={{ color: 'var(--muted)' }}>
                  score {hit.score.toFixed(4)} · bm25 {hit.bm25.toFixed(2)} · tfidf {hit.tfidf.toFixed(2)}
                </span>
              </div>
              <p className="text-xs leading-relaxed">
                {hit.text.split(/(\s+)/).map((tok, i) => {
                  const clean = tok.toLowerCase().replace(/[^a-z0-9_]/g, '');
                  const matched = clean.length > 1 && results.qSet.has(clean);
                  return matched ? (
                    <mark key={i} className="rounded px-0.5" style={{ background: 'var(--gold-bg)', color: 'var(--text)' }}>
                      {tok}
                    </mark>
                  ) : (
                    <React.Fragment key={i}>{tok}</React.Fragment>
                  );
                })}
              </p>
            </div>
          ))}
        </div>

        <div className="lg:col-span-5 rounded-xl border p-4 space-y-3" style={{ background: 'var(--surface)', borderColor: 'var(--border)' }}>
          <h3 className="text-xs font-semibold">Add Your Own Document (.txt / paste)</h3>
          <textarea
            id="rag-custom-doc"
            name="rag-custom-doc"
            rows={4}
            placeholder="Paste notes or documentation text to chunk and retrieve locally..."
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            className="w-full p-2.5 rounded-lg border text-xs"
            style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}
          />
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={addCustomDoc}
              disabled={!customText.trim()}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer disabled:opacity-40"
              style={{ background: 'var(--accent)', color: 'var(--accent-text)' }}
            >
              Add to Local Index
            </button>
            <label className="text-xs font-medium px-3 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer" style={{ background: 'var(--surface-2)', borderColor: 'var(--border)' }}>
              <Upload size={12} /> Load .txt/.md
              <input
                type="file"
                accept=".txt,.md,text/plain,text/markdown"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  const txt = (await file.text()).slice(0, 20_000);
                  setDocs((prev) => [...prev, { id: file.name.slice(0, 24), section: 'uploaded', text: txt }]);
                  e.target.value = '';
                }}
              />
            </label>
          </div>
        </div>
      </div>
    </div>
  );
};
