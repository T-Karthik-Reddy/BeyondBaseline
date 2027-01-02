from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[dict]:
    """Split text into overlapping character chunks with start/end offsets.

    Returns a list of dicts: {"text": str, "start": int, "end": int}.
    Invariant:
      - chunk_size must be positive.
      - overlap >= 0. If overlap >= chunk_size, clamp effective stride to >= 1
        (or clamp overlap to chunk_size - 1) so chunking always makes forward progress.
      - No characters at the end of the document may be dropped.
      - text == original[start:end] for every chunk (before any citation trimming).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []

    # BUG 1: stride is computed without clamping overlap < chunk_size (can be 0 or negative).
    stride = chunk_size - overlap
    chunks: list[dict] = []
    pos = 0
    max_iters = len(text) + 5
    iters = 0
    # BUG 2: loop stops when pos + chunk_size > len(text), dropping the trailing partial chunk.
    while pos + chunk_size <= len(text):
        iters += 1
        if iters > max_iters:
            raise RuntimeError("chunker stalled: non-positive stride")
        end = pos + chunk_size
        chunks.append({"text": text[pos:end], "start": pos, "end": end})
        pos += stride
    return chunks
