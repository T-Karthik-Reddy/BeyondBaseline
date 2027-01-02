from __future__ import annotations

from queue_mgr import RequestQueue
from scheduler import pack_batches


def serve_requests(
    requests: list[dict],
    model_fn,
    max_batch_size: int = 4,
    max_tokens: int = 256,
) -> list[dict]:
    """Run dynamic batching and return responses in the ORIGINAL request order.

    model_fn(batch: list[dict]) -> list[dict] returns one response per input request
    in the same order as batch.
    """
    if not requests:
        return []

    indexed = [(idx, req) for idx, req in enumerate(requests)]
    # Sort by token length to minimize padding inside each batch
    indexed.sort(key=lambda pair: (pair[1]["tokens"], pair[0]))

    ordered_reqs = [req for _, req in indexed]
    batches = pack_batches(ordered_reqs, max_batch_size=max_batch_size, max_tokens=max_tokens)

    # BUG 1: appends outputs in length-sorted batch order instead of restoring original request order.
    responses: list[dict] = []
    for batch in batches:
        responses.extend(model_fn(batch))
    return responses


def drain_queue_batches(requests: list[dict], max_batch_size: int = 4) -> list[list[dict]]:
    """Push requests through RequestQueue and flush any trailing partial batch."""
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
