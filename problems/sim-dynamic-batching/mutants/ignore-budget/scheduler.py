from __future__ import annotations


def pack_batches(
    requests: list[dict],
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[list[dict]]:
    batches: list[list[dict]] = []
    current: list[dict] = []
    for req in requests:
        # MUTANT: ignores max_tokens budget
        if len(current) >= max_batch_size:
            batches.append(current)
            current = []
        current.append(req)
    if current:
        batches.append(current)
    return batches
