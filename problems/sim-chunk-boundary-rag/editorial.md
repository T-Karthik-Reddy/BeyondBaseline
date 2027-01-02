# Editorial: The Disappearing Tail

All three defects in this RAG ingestion pipeline are classic boundary bugs that stay completely invisible on tidy unit fixtures where `len(doc) == chunk_size`, `overlap == 0`, and lines have no leading indentation. In production, real documents and user-tunable retrieval configs break every one of those assumptions simultaneously.

## Root Causes and Math/Intuition

1. **Zero or negative stride (`chunker.py`).** A sliding window advances by `stride = chunk_size - overlap`. When a tenant configures `overlap >= chunk_size`, `stride <= 0`. The cursor either stays pinned forever (`stride == 0`, infinite loop) or marches backward into negative Python slice indices (`stride < 0`), duplicating garbage spans until the worker times out or exhausts memory. The loop invariant required for termination is strictly increasing start offset: `start[i+1] > start[i]`, which holds if and only if `stride >= 1`, i.e., `effective_overlap = min(max(0, overlap), chunk_size - 1)`.

2. **Dropped trailing partial chunk (`chunker.py`).** Using `while pos + chunk_size <= len(text)` enforces exact-size windows and discards the remainder of length `r = len(text) - pos` whenever `0 < r < chunk_size`. In legal contracts, policies, and meeting transcripts, the most decisive language (signatures, liability caps, footnotes, exceptions) frequently sits in the final paragraph. Replacing the condition with `while pos < len(text)` and clamping `end = min(pos + chunk_size, len(text))` guarantees coverage of the entire `[0, len(text))` interval, and breaking when `end == len(text)` avoids emitting redundant sub-suffixes inside the final window.

3. **Citation offset drift (`citations.py`).** `raw_text.strip()` discards `L = len(raw_text) - len(raw_text.lstrip())` leading whitespace characters. Calling `.find(needle)` on the stripped string returns a local index `idx_trimmed = idx_raw - L`. Adding `idx_trimmed` directly to `chunk["start"]` shifts every highlighted span left by `L` characters. Either search directly on the unmodified `raw_text`, or explicitly add `L` back into the global offset so the coordinate invariant `original_doc[start:end] == quote == needle` holds identically.

## Production Failure Signature

In real deployments, these bugs manifest as stalled ingestion queues with 100% CPU spikes on a single worker, elevated "information not found" rates concentrated on short appendices and final sections, and UI citation viewers highlighting partial words shifted left by indentation depth.

## Complexity

Let `N = len(text)` and `S = max(1, chunk_size - overlap)`. Chunking runs in `O(N / S)` iterations and `O(N * chunk_size / S)` total emitted character memory. Citation lookup runs in `O(chunk_size)` per chunk with `O(1)` extra space when searching `raw_text` directly.

## Prevention

Enforce property-based invariants in CI across random `chunk_size`, `overlap`, and document lengths: (a) strictly increasing `start` offsets and guaranteed termination even for `overlap >= chunk_size`; (b) full coverage `chunks[-1]["end"] == len(text)`; and (c) round-trip coordinate identity `original_doc[start:end] == text` on indented, multi-line inputs containing tabs and spaces.
