from __future__ import annotations

from batcher import drain_queue_batches, serve_requests


def run_diagnosis() -> None:
    """Smoke check that passes on uniform, exact-multiple, small-token batches.

    TODO: Strengthen this test to catch:
      1. Responses returned out of original request order when lengths vary
      2. Trailing partial batch dropped by RequestQueue.flush()
      3. Oversized batches violating max_tokens budget in pack_batches()
    """
    reqs = [
        {"id": "r0", "tokens": 10},
        {"id": "r1", "tokens": 10},
        {"id": "r2", "tokens": 10},
        {"id": "r3", "tokens": 10},
    ]
    res = serve_requests(reqs, lambda batch: [{"id": r["id"]} for r in batch], max_batch_size=4, max_tokens=256)
    assert [r["id"] for r in res] == ["r0", "r1", "r2", "r3"]
    batches = drain_queue_batches(reqs, max_batch_size=4)
    assert len(batches) == 1 and len(batches[0]) == 4
