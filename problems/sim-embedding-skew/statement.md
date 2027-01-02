# The Index From Two Different Models

A RAG pipeline worked cleanly while both document indexing and query encoding used `EncoderV1`. When the team rolled out `EncoderV2` for queries, three failures hit simultaneously:

1. `build_index(docs, enc_v2)` still embedded documents with legacy `EncoderV1` and tagged the index `"v1"`.
2. Similarity scoring returned raw dot products instead of L2-normalized cosine similarity, allowing high-norm outlier documents to dominate top-k results.
3. `Retriever.retrieve()` never checked whether `index.embedding_version` matched `encoder.version`, silently returning meaningless rankings across two incompatible vector spaces.

## How it should behave

- `build_index(docs, encoder)` must embed `docs` using the provided `encoder` and store `encoder.version` on the returned `VectorIndex`.
- `score_documents(query_vec, doc_matrix)` must compute L2-normalized cosine similarity in `[-1, 1]` (guarding against zero-norm vectors).
- `Retriever.retrieve(query, top_k)` must raise `EmbeddingVersionMismatchError` whenever `self.index.embedding_version != self.encoder.version`.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an `AssertionError` on each single-bug version.

### 2. Patch
Fix the three bugs in `index.py`, `scoring.py`, and `retriever.py` without changing `encoders.py` or public signatures.
