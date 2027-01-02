from __future__ import annotations


def build_citation(original_doc: str, chunk: dict, needle: str) -> dict | None:
    """Locate needle inside chunk and return a citation span in original_doc coordinates."""
    raw_text = chunk["text"]
    local_idx = raw_text.find(needle)
    if local_idx == -1:
        return None
    start = chunk["start"] + local_idx
    end = start + len(needle)
    return {
        "start": start,
        "end": end,
        "quote": original_doc[start:end],
    }
