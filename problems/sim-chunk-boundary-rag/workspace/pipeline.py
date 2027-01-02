from __future__ import annotations

from chunker import chunk_text
from citations import build_citation


def index_and_cite(
    document: str,
    query: str,
    chunk_size: int = 80,
    overlap: int = 20,
) -> dict:
    chunks = chunk_text(document, chunk_size=chunk_size, overlap=overlap)
    matches = []
    for ch in chunks:
        cit = build_citation(document, ch, query)
        if cit is not None:
            matches.append(cit)
    return {
        "num_chunks": len(chunks),
        "chunks": chunks,
        "citations": matches,
    }
