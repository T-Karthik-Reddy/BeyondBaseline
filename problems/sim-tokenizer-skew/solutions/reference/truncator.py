"""Token sequence truncation helper (fixed)."""
from __future__ import annotations


def truncate_ids(token_ids: list[int], max_len: int) -> list[int]:
    """Truncate sequence from the right so the leading prompt header is preserved."""
    if max_len <= 0:
        return []
    return list(token_ids[:max_len])
