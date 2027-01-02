from __future__ import annotations


def pack_batches(
    requests: list[dict],
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[list[dict]]:
    batches: list[list[dict]] = []
    cur: list[dict] = []
    tok_sum = 0
    for req in requests:
        t = int(req["tokens"])
        if cur and (len(cur) == max_batch_size or tok_sum + t > max_tokens):
            batches.append(cur)
            cur = [req]
            tok_sum = t
        else:
            cur.append(req)
            tok_sum += t
    if cur:
        batches.append(cur)
    return batches
