from __future__ import annotations


def pack_batches(
    requests: list[dict],
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[list[dict]]:
    """Group requests into batches respecting both max_batch_size and max_tokens.

    Each request is a dict with keys: {"id": str, "tokens": int, ...}.
    If a single request exceeds max_tokens, place it alone in its own batch.
    """
    batches: list[list[dict]] = []
    current: list[dict] = []
    for req in requests:
        # BUG 3: ignores max_tokens budget completely; only checks max_batch_size.
        if len(current) >= max_batch_size:
            batches.append(current)
            current = []
        current.append(req)
    if current:
        batches.append(current)
    return batches
