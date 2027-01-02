# The Disappearing Tail: RAG Chunking & Citation Drift

A RAG ingestion pipeline passed its smoke tests on clean, single-line sample paragraphs. After rollout, users reported three production failures:

1. Setting `overlap >= chunk_size` in a tenant config caused ingestion workers to stall or raise a non-positive stride error.
2. Final clauses at the end of contracts were completely unsearchable because the last partial chunk never appeared in the index.
3. Highlighted citations shifted several characters to the left on indented paragraphs, pointing at the wrong text in the source viewer.

## How it should behave

- `chunk_text(text, chunk_size, overlap)` must always advance strictly forward (`stride >= 1`). If `overlap >= chunk_size`, clamp the effective overlap to `chunk_size - 1` (or stride to `max(1, chunk_size - overlap)`).
- Every character up to `len(text)` must be covered: for any non-empty string, `chunks[-1]["end"] == len(text)`.
- Every chunk must preserve exact coordinates: `text[chunk["start"]:chunk["end"]] == chunk["text"]`.
- `build_citation(original_doc, chunk, needle)` must return a span where `original_doc[start:end] == quote == needle`, even when `chunk["text"]` begins or ends with whitespace.
- Empty input returns `[]`.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repository and raises an `AssertionError` (or uncaught exception) on every single-bug mutant.

### 2. Patch
Fix the bugs in `chunker.py` and `citations.py` while keeping all function signatures intact.
