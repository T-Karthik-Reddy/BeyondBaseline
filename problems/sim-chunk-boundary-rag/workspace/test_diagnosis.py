from __future__ import annotations

from chunker import chunk_text
from citations import build_citation


def run_diagnosis() -> None:
    """Smoke check that passes on the clean repo.

    TODO: Strengthen this test so it fails on each of the three bugs:
      1. overlap >= chunk_size (zero or negative stride)
      2. trailing partial chunk dropped when len(text) is not a multiple of chunk_size
      3. citation offsets drifting when chunks have leading whitespace
    """
    doc = "Alpha beta gamma delta. Epsilon zeta eta theta."
    chunks = chunk_text(doc, chunk_size=len(doc), overlap=0)
    assert len(chunks) >= 1
    cit = build_citation(doc, chunks[0], "Alpha")
    assert cit is not None
    assert doc[cit["start"]:cit["end"]] == "Alpha"
