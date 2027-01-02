from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text:
        return []
    stride = max(1, chunk_size - max(0, overlap))
    out: list[dict] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        out.append({"text": text[start:end], "start": start, "end": end})
        if end >= len(text):
            break
        start += stride
    return out
