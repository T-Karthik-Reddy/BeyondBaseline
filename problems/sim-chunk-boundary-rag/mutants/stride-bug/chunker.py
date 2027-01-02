from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []
    # MUTANT: no guard against overlap >= chunk_size
    stride = chunk_size - overlap
    chunks: list[dict] = []
    pos = 0
    n = len(text)
    max_iters = n + 5
    iters = 0
    while pos < n:
        iters += 1
        if iters > max_iters:
            raise RuntimeError("chunker stalled: non-positive stride")
        end = min(pos + chunk_size, n)
        chunks.append({"text": text[pos:end], "start": pos, "end": end})
        if end == n:
            break
        pos += stride
    return chunks
