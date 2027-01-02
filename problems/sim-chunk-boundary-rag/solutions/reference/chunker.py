from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[dict]:
    """Split text into overlapping character chunks with start/end offsets."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if not text:
        return []

    effective_overlap = min(overlap, chunk_size - 1)
    stride = chunk_size - effective_overlap
    chunks: list[dict] = []
    pos = 0
    n = len(text)
    while pos < n:
        end = min(pos + chunk_size, n)
        chunks.append({"text": text[pos:end], "start": pos, "end": end})
        if end == n:
            break
        pos += stride
    return chunks
