from __future__ import annotations


def build_citation(original_doc: str, chunk: dict, needle: str) -> dict | None:
    raw = chunk["text"]
    leading = len(raw) - len(raw.lstrip())
    trimmed = raw.strip()
    pos = trimmed.find(needle)
    if pos == -1:
        return None
    start = chunk["start"] + leading + pos
    end = start + len(needle)
    return {"start": start, "end": end, "quote": original_doc[start:end]}
