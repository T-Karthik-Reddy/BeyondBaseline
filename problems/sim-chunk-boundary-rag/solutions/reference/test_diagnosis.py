from __future__ import annotations

from chunker import chunk_text
from citations import build_citation


def run_diagnosis() -> None:
    # 1. Catch zero/negative stride when overlap >= chunk_size
    doc_stride = "abcdefghij"
    c_eq = chunk_text(doc_stride, chunk_size=4, overlap=4)
    assert len(c_eq) > 0, "equal overlap/chunk_size must terminate and return chunks"
    assert all(c_eq[i]["start"] < c_eq[i + 1]["start"] for i in range(len(c_eq) - 1)), (
        "chunk start offsets must strictly increase"
    )
    c_gt = chunk_text(doc_stride, chunk_size=4, overlap=7)
    assert len(c_gt) > 0 and c_gt[-1]["end"] == len(doc_stride), (
        "overlap > chunk_size must still make forward progress to end of document"
    )

    # 2. Catch dropped trailing partial chunk
    doc_tail = "The quick brown fox jumps over the lazy dog. FINAL_CLAUSE"
    c_tail = chunk_text(doc_tail, chunk_size=20, overlap=5)
    assert c_tail[-1]["end"] == len(doc_tail), "trailing partial chunk was dropped"
    assert "FINAL_CLAUSE" in c_tail[-1]["text"], "final document text missing from last chunk"

    # 3. Catch citation offset drift from stripped leading whitespace
    doc_ws = "Intro.\n    IMPORTANT_TERM appears after indentation."
    chunk_ws = {"text": "    IMPORTANT_TERM appears after indentation.", "start": 7, "end": len(doc_ws)}
    cit = build_citation(doc_ws, chunk_ws, "IMPORTANT_TERM")
    assert cit is not None, "citation should find needle inside chunk"
    assert cit["quote"] == "IMPORTANT_TERM", f"citation quote drifted: {cit['quote']!r}"
    assert doc_ws[cit["start"]:cit["end"]] == "IMPORTANT_TERM", "citation offsets do not slice original doc"
