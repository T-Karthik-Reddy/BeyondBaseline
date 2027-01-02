# Editorial: TF-IDF Matrix with Smooth IDF

## Core Intuition & Math

TF-IDF converts token counts into weighted vectors emphasizing terms that distinguish a document from the corpus. Stopwords appearing everywhere get down-weighted; rare, topical terms stand out.

For `N` documents, term `t` in document `d`, and document frequency `df(t)` (documents containing `t`):

- `tf(d, t) = count(t ∈ d)`
- `idf(t) = ln((1 + N) / (1 + df(t))) + 1`
- `raw(d, t) = tf(d, t) × idf(t)`
- `tfidf(d, :) = raw(d, :) / ‖raw(d, :)‖₂`

Adding `1` to numerator and denominator (smooth IDF) behaves like one virtual document containing every vocabulary term. Adding `+ 1` outside `ln` ensures universal terms keep weight `1.0` instead of vanishing to `0.0`.

## Algorithm Walkthrough

1. **Deterministic vocabulary:** Collect unique tokens across `docs`, sort into `vocab`, and build `idx = {t: i for i, t in enumerate(vocab)}`.
2. **Count `tf` and `df`:** Allocate dense `float64` arrays `tf` (`(N, V)`) and `df` (`(V,)`). For each row `r`, increment `tf[r, idx[t]]` per token occurrence and increment `df[idx[t]]` once per element of `set(d)`.
3. **Smooth IDF scaling:** Compute `idf = np.log((1.0 + n) / (1.0 + df)) + 1.0`, then broadcast-multiply `mat = tf * idf[None, :]`.
4. **L2 row normalization:** Compute `norms = np.linalg.norm(mat, axis=1, keepdims=True)` and return `np.where(norms > 0, mat / np.maximum(norms, 1e-12), 0.0)` alongside `vocab`. Unit-norm rows turn cosine similarity into a dot product.

## Complexity

Let `T` be total tokens, `N` documents, and `V` vocabulary size.

- **Time:** `O(V log V + T + N × V)` for sorting, counting, and dense scaling/normalization.
- **Space:** `O(N × V)` for the dense matrix.

## Edge Cases & Numerical Pitfalls

- **Empty documents:** Row `[]` has norm `0.0`. `np.maximum(norms, 1e-12)` prevents divide-by-zero warnings inside `np.where`'s eager branch evaluation.
- **Empty vocabulary (`V = 0`):** Cleanly returns shape `(N, 0)` and `[]`.
- **Single document (`N = 1`):** `idf = ln(2 / 2) + 1 = 1.0`, reducing to L2-normalized raw counts.

## Production Lessons

This matches `scikit-learn`'s `TfidfVectorizer(smooth_idf=True, norm="l2")` on pre-tokenized text. At web scale, dense `(N, V)` arrays are infeasible—production systems use CSR sparse matrices or inverted indexes, persist `vocab`/`idf` fitted strictly on training data to avoid leakage, and add sublinear TF or BM25 saturation for long documents.
