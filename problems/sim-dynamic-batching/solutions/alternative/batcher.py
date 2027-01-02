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
    pos_by_id = {req["id"]: i for i, req in enumerate(requests)}
    sorted_reqs = sorted(requests, key=lambda r: (r["tokens"], pos_by_id[r["id"]]))
    batches = pack_batches(sorted_reqs, max_batch_size=max_batch_size, max_tokens=max_tokens)
    by_id: dict[str, dict] = {}
    for batch in batches:
        for req, out in zip(batch, model_fn(batch)):
            by_id[req["id"]] = out
    return [by_id[req["id"]] for req in requests]


def drain_queue_batches(requests: list[dict], max_batch_size: int = 4) -> list[list[dict]]:
    q = RequestQueue(max_batch_size=max_batch_size)
    batches = []
    for req in requests:
        b = q.enqueue(req)
        if b is not None:
            batches.append(b)
    rem = q.flush()
    if rem:
        batches.append(rem)
    return batches
