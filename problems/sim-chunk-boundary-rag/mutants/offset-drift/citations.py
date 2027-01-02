from __future__ import annotations


def build_citation(original_doc: str, chunk: dict, needle: str) -> dict | None:
    raw_text = chunk["text"]
    # MUTANT: strips whitespace without adding leading whitespace offset
    trimmed = raw_text.strip()
    local_idx = trimmed.find(needle)
    if local_idx == -1:
        return None
    start = chunk["start"] + local_idx
    end = start + len(needle)
    return {
        "start": start,
        "end": end,
        "quote": original_doc[start:end],
    }
