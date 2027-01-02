from __future__ import annotations


def build_citation(original_doc: str, chunk: dict, needle: str) -> dict | None:
    """Locate needle inside chunk and return a citation span in original_doc coordinates.

    Returns {"start": int, "end": int, "quote": str} where:
      original_doc[start:end] == quote == needle
    or None if needle is not found in the chunk.
    """
    raw_text = chunk["text"]
    # BUG 3: strips leading/trailing whitespace before finding the offset,
    # without adjusting for the stripped leading whitespace length.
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
