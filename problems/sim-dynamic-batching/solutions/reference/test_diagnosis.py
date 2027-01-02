from __future__ import annotations

from batcher import drain_queue_batches, serve_requests
from scheduler import pack_batches


def run_diagnosis() -> None:
    # 1. Catch responses returned out of original request order
    reqs = [
        {"id": "long", "tokens": 80},
        {"id": "short", "tokens": 10},
        {"id": "mid", "tokens": 40},
    ]
    res = serve_requests(reqs, lambda batch: [{"id": r["id"]} for r in batch], max_batch_size=4, max_tokens=200)
    assert [r["id"] for r in res] == ["long", "short", "mid"], (
        f"responses out of order: {[r['id'] for r in res]}"
    )

    # 2. Catch dropped trailing partial batch on queue flush
    stream = [{"id": f"r{i}", "tokens": 10} for i in range(5)]
    emitted = drain_queue_batches(stream, max_batch_size=3)
    flat_ids = [r["id"] for b in emitted for r in b]
    assert flat_ids == ["r0", "r1", "r2", "r3", "r4"], (
        f"trailing partial batch dropped on flush: {flat_ids}"
    )

    # 3. Catch scheduler ignoring max_tokens budget
    heavy = [
        {"id": "a", "tokens": 60},
        {"id": "b", "tokens": 60},
        {"id": "c", "tokens": 60},
    ]
    batches = pack_batches(heavy, max_batch_size=4, max_tokens=100)
    for b in batches:
        total = sum(r["tokens"] for r in b)
        assert len(b) == 1 or total <= 100, f"batch exceeded max_tokens budget: {total} > 100"
