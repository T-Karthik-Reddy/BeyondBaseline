# Broken Hybrid RAG Service

An AI-generated retrieval service passed basic smoke tests, yet production evaluation revealed:
- Multi-hop recall dropped sharply on filtered queries (`section` filters return nothing or wrong chunks).
- Very long filler chunks outscore concise exact matches.
- Worker memory grows monotonically with every unique user query.

## Dual Scoring + Mid-Session Constraint Shift

### 1. Diagnosis — `test_diagnosis.py`
Implement `check_rag(chunk_document, Retriever, QueryCache)` in `test_diagnosis.py`:
- Must **pass** on the clean reference implementation.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `missing-norm` (`retriever.py`)
  2. `dropped-metadata` (`chunker.py`)
  3. `unbounded-cache` (`cache.py`)

### 2. Patch — Fix All 3 Modules
- **`chunker.py`**: Preserve `doc_id`, `section`, and `version` metadata on every emitted chunk dict (`{"text": ..., "metadata": {...}}`).
- **`retriever.py`**: L2-normalize both index embeddings and query embeddings before inner-product scoring, AND apply `section` metadata filter when provided.
- **`cache.py`**: Enforce a bounded capacity (`max_size` default `32`) evicting the oldest / least-recently-used entry when full.

> **Note:** After passing the base checks, a **Mid-Session Constraint Shift** triggers verifying strict bounded cache size `<= 32` under a 250-query burst plus cache reuse on hot queries!
