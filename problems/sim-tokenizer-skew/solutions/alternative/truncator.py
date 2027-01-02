"""Alternative valid right-truncator using itertools.islice."""
from __future__ import annotations

from itertools import islice


def truncate_ids(token_ids: list[int], max_len: int) -> list[int]:
    if max_len <= 0:
        return []
    return list(islice(token_ids, max_len))
