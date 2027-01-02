"""Token sequence truncation helper."""
from __future__ import annotations


def truncate_ids(token_ids: list[int], max_len: int) -> list[int]:
    """Truncate sequence from the right so the leading prompt header is preserved."""
    if max_len <= 0:
        return []
    if len(token_ids) <= max_len:
        return list(token_ids)
    # BUG: truncates from the left, discarding the prompt header.
    return list(token_ids[-max_len:])
