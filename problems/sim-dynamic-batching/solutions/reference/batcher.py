from __future__ import annotations

from queue_mgr import RequestQueue
from scheduler import pack_batches


def serve_requests(
    requests: list[dict],
    model_fn,
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[dict]:
    if not requests:
        return []

    indexed = [(idx, req) for idx, req in enumerate(requests)]
    indexed.sort(key=lambda pair: (pair[1]["tokens"], pair[0]))

    ordered_reqs = [req for _, req in indexed]
    batches = pack_batches(ordered_reqs, max_batch_size=max_batch_size, max_tokens=max_tokens)

    sorted_outputs: list[dict] = []
    for batch in batches:
        sorted_outputs.extend(model_fn(batch))

    restored: list[dict | None] = [None] * len(requests)
    for (orig_idx, _), out in zip(indexed, sorted_outputs):
        restored[orig_idx] = out
    return [r for r in restored if r is not None]


def drain_queue_batches(requests: list[dict], max_batch_size: int = 4) -> list[list[dict]]:
    q = RequestQueue(max_batch_size=max_batch_size)
    emitted: list[list[dict]] = []
    for req in requests:
        b = q.enqueue(req)
        if b is not None:
            emitted.append(b)
    tail = q.flush()
    if tail:
        emitted.append(tail)
    return emitted
