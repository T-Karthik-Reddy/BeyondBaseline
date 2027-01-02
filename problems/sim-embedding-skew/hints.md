## Hint 1: Conceptual
Embeddings from different model versions live in completely different coordinate systems (here `EncoderV2` applies an orthogonal rotation relative to `EncoderV1`). Comparing vectors across versions produces plausible-looking floating-point numbers that mean nothing.

## Hint 2: Diagnostic
Write three targeted checks:
1. Build an index with `EncoderV2` and assert both `embedding_version == "v2"` and exact equality with `enc_v2.encode(docs)`.
2. Score a tiny-norm exact match against a huge-norm nearly orthogonal vector and assert the aligned vector wins with score `1.0`.
3. Construct a `VectorIndex` with version `"v1"`, wrap it in `Retriever(idx_v1, enc_v2)`, and assert `EmbeddingVersionMismatchError` is raised.

## Hint 3: Implementation
- In `index.py`, call `encoder.encode(docs)` and pass `embedding_version=encoder.version`.
- In `scoring.py`, divide `d @ q` by `np.maximum(np.linalg.norm(d, axis=1), 1e-12) * max(float(np.linalg.norm(q)), 1e-12)`.
- In `retriever.py`, compare `self.index.embedding_version != self.encoder.version` and raise `EmbeddingVersionMismatchError`.
