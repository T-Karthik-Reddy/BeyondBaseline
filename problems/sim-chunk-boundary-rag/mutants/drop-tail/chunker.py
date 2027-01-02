from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []
    stride = max(1, chunk_size - max(0, overlap))
    chunks: list[dict] = []
    pos = 0
    n = len(text)
    # MUTANT: drops trailing partial chunk
    while pos + chunk_size <= n:
        end = pos + chunk_size
        chunks.append({"text": text[pos:end], "start": pos, "end": end})
        pos += stride
    return chunks
