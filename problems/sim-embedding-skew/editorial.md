# Editorial: The Index From Two Different Models

Embedding-skew incidents are among the hardest RAG bugs to diagnose because nothing crashes: the vector index still returns `top_k` documents with finite floating-point scores. When the starter test uses `EncoderV1` for both indexing and querying on similar-length documents, all three bugs stay completely invisible.

## Root Causes

**1. Stale legacy encoder in index construction (`index.py`).**
`build_index(docs, encoder)` ignored the supplied `encoder` argument, instantiated `EncoderV1(dim=encoder.dim)` directly, and tagged the resulting `VectorIndex` as `"v1"`. In real migrations this happens when an offline batch re-indexing job still points at a pinned legacy model checkpoint or hardcoded feature-flag path while online query serving moves forward to `v2`. Because `EncoderV2` lives in a rotated coordinate system relative to `EncoderV1`, dot products between `v2` queries and `v1` documents collapse to near-random noise even though vector dimensions match (`dim == 8`).

**2. Unnormalized dot product scoring (`scoring.py`).**
`score_documents()` returned `d @ q` without dividing by the L2 norms of `d` and `q`. Under raw dot-product scoring, similarity scales linearly with document vector magnitude. Any verbose or repetitive document with a large L2 norm can outscore a short, exact match that points in the exact same direction as the query. After an embedding model migration—where vector norm distributions frequently shift—unnormalized scoring turns retrieval recall upside down. Dividing by `max(||q||, 1e-12) * max(||d_i||, 1e-12)` restores scale-invariant cosine similarity bounded to `[-1, 1]`.

**3. Missing version compatibility guard (`retriever.py`).**
`Retriever.retrieve()` never verified that `self.index.embedding_version == self.encoder.version`. Without a fail-fast runtime check, mismatched deployments silently degrade into hallucination generators rather than triggering an immediate alert or rollback. Raising `EmbeddingVersionMismatchError` turns a subtle multi-day accuracy incident into an obvious, actionable error at the exact service boundary where skew occurs.

## Production Failure Signature

In production RAG systems, this combination produces:
- Recall@k dropping off a cliff immediately after a query-encoder deployment while latency and HTTP 200 rates stay flat (version skew without a guard).
- Long boilerplate documents suddenly crowding out concise, exact-match passages in top-k results (unnormalized dot product).
- Re-indexing pipelines completing cleanly with green job statuses while serving metrics fail to recover (stale encoder path in index builder).

## Complexity and Performance

Using the passed-in `encoder` does not change indexing complexity. Computing L2 norms adds `O(N * d)` work once per batch of `N` documents and `O(d)` for the query—and in production vector databases, document vectors are typically normalized once at write time so query-time scoring stays a pure dot product. Checking `embedding_version` equality is `O(1)`.

## Prevention

1. Store `embedding_model` and `embedding_version` as immutable metadata on every index snapshot, and refuse to serve queries if metadata mismatches the active encoder.
2. Run dual-write shadow indexing during encoder migrations (`index_v1` and `index_v2` side by side) and switch query traffic atomically only after offline recall@k parity checks pass.
3. Include a unit test with extreme norm asymmetry (for example `0.2x` vs `50x`) to prove similarity ranking depends strictly on angle, not magnitude.
