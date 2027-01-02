## Hint 1: Conceptual
Test three boundary conditions separately: what happens when `overlap` equals or exceeds `chunk_size`, what happens when `len(text)` is not evenly divisible by `chunk_size`, and what happens when a chunk starts with spaces or tabs.

## Hint 2: Diagnostic
Inspect the loop termination condition in `chunker.py` (`pos + chunk_size <= len(text)` vs `pos < len(text)`) and compare `raw_text.strip().find(needle)` against `raw_text.find(needle)` in `citations.py`.

## Hint 3: Implementation
- Compute `stride = max(1, chunk_size - max(0, overlap))` (or clamp `overlap` to `chunk_size - 1`).
- Loop while `pos < len(text)`, slice `end = min(pos + chunk_size, len(text))`, and break once `end == len(text)`.
- Either search directly on `raw_text`, or add `leading = len(raw_text) - len(raw_text.lstrip())` when computing `start`.
