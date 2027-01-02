from __future__ import annotations


def pack_batches(
    requests: list[dict],
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[list[dict]]:
    batches: list[list[dict]] = []
    current: list[dict] = []
    current_tokens = 0
    for req in requests:
        tok = int(req["tokens"])
        would_exceed_size = len(current) >= max_batch_size
        would_exceed_tokens = bool(current) and (current_tokens + tok > max_tokens)
        if would_exceed_size or would_exceed_tokens:
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(req)
        current_tokens += tok
    if current:
        batches.append(current)
    return batches
