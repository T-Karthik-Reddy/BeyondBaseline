# Editorial: Three Classic RAG Production Failures

Retrieval-Augmented Generation pipelines fail silently when vector geometry, metadata plumbing, or cache lifecycle contracts drift. Each defect here degrades ranking accuracy, filter correctness, or worker stability without raising an exception.

## Root Causes & Math

1. **Unnormalized dot-product scoring (`missing-norm`, `retriever.py`)**: Raw inner product computes `⟨e, q⟩ = ‖e‖₂ · ‖q‖₂ · cos(θ)`. Because vector magnitude scales linearly with score, high-norm boilerplate chunks outrank concise, exact matches whose cosine similarity `cos(θ)` is higher. L2-normalizing both index and query vectors collapses inner product to pure cosine similarity in `[-1, 1]`.
2. **Dropped metadata during chunking (`dropped-metadata`, `chunker.py`)**: Returning `{"text": piece, "metadata": {}}` discards `doc_id`, `section`, and `version`. Downstream metadata filtering (`chunk.get("metadata", {}).get("section") != section`) then silently drops every candidate, returning empty results for filtered queries.
3. **Unbounded in-memory caching (`unbounded-cache`, `cache.py`)**: Storing query results in a plain Python `dict` guarantees monotonic memory growth under diverse traffic. Under sustained unique queries, heap usage scales `O(Q)` until an OOM kill occurs.

## Solution Walkthrough

- **`chunker.py`**: Copy `base_meta = dict(doc.get("metadata", {}))` once per document and clone it per chunk (`meta = dict(base_meta)`), attaching `chunk_index` so every chunk retains `doc_id`, `section`, and `version` without sharing mutable dict references.
- **`retriever.py`**: Define `_l2_normalize(mat, axis=-1, eps=1e-12)` as `mat / np.maximum(np.linalg.norm(mat, axis=axis, keepdims=True), eps)`. Normalize the index matrix once in `__init__` and each query in `search`. Compute `scores = self.embeddings @ q_norm`, apply the `section` filter when provided, and sort descending to return `top_k`.
- **`cache.py`**: Back `QueryCache` with `collections.OrderedDict`. Promote hits on `get` via `move_to_end(key)`. On `put`, insert/update, move to the tail, and evict oldest entries via `popitem(last=False)` while `len(self._store) > self.max_size` (default `32`).

## Complexity & Tradeoffs

Pre-normalizing `M` embeddings of dimension `D` costs `O(M · D)` once at build time. Exact search takes `O(M · D)` plus `O(M log M)` sorting (or `O(M log top_k)` with `argpartition` for large indexes). OrderedDict LRU operations (`get`, `put`, eviction) are amortized `O(1)` time and strictly `O(max_size)` space.

## Edge Cases & Diagnostic Pitfalls

- **Zero vectors**: Clamping norms with `eps = 1e-12` prevents `NaN` propagation on degenerate embeddings.
- **Chunk termination**: Breaking when `start + chunk_size >= len(text)` avoids redundant tail slivers.
- **Burst validation**: Under the 250-query constraint shift, testing both `len(cache) <= 32` and hit retention for a hot key distinguishes true LRU eviction from clearing or FIFO bugs.

## Production Lesson

Treat cosine normalization, metadata propagation, and bounded memory as hard interface invariants. Test them with high-norm distractors, strict metadata filters, and query bursts well above cache capacity.
