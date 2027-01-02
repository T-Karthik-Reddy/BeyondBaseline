"""Token sequence truncation helper (mutant: left-truncation)."""
from __future__ import annotations


def truncate_ids(token_ids: list[int], max_len: int) -> list[int]:
    if max_len <= 0:
        return []
    if len(token_ids) <= max_len:
        return list(token_ids)
    return list(token_ids[-max_len:])
