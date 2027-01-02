import json

from batcher import drain_queue_batches, serve_requests
from scheduler import pack_batches


def run_extract(seed: int = 915):
    budget = 100 + (seed % 5) * 10
    requests = [
        {"id": "req-0", "tokens": 90},
        {"id": "req-1", "tokens": 15},
        {"id": "req-2", "tokens": 55},
        {"id": "req-3", "tokens": 20},
        {"id": "req-4", "tokens": 70},
        {"id": "req-5", "tokens": 150},  # single request > budget
        {"id": "req-6", "tokens": 45},
    ]

    seen_batches = []

    def fake_model(batch):
        seen_batches.append([r["tokens"] for r in batch])
        return [{"id": r["id"], "ans": f"ok:{r['id']}"} for r in batch]

    responses = serve_requests(requests, fake_model, max_batch_size=3, max_tokens=budget)
    packed = pack_batches(
        [
            {"id": "a", "tokens": 60},
            {"id": "b", "tokens": 60},
            {"id": "c", "tokens": 60},
            {"id": "d", "tokens": 20},
        ],
        max_batch_size=4,
        max_tokens=100,
    )
    emitted = drain_queue_batches(requests, max_batch_size=3)
    flat_emitted = [r["id"] for b in emitted for r in b]

    # Phase-2 Constraint Shift: 24-request mixed short+long prompt burst.
    burst_lengths = [
        8, 175, 12, 110, 16, 80, 20, 140,
        10, 95, 14, 165, 18, 85, 11, 130,
        15, 105, 19, 155, 9, 120, 13, 170,
    ]
    burst = [{"id": f"burst-{i}", "tokens": tok} for i, tok in enumerate(burst_lengths)]
    burst_batches = []

    def burst_model(batch):
        burst_batches.append([int(r["tokens"]) for r in batch])
        return [{"id": r["id"], "ans": f"ok:{r['id']}"} for r in batch]

    burst_responses = serve_requests(burst, burst_model, max_batch_size=4, max_tokens=160)
    burst_order_ok = bool([r["id"] for r in burst_responses] == [r["id"] for r in burst])
    burst_budget_ok = bool(
        all(len(b) <= 4 and (len(b) == 1 or sum(b) <= 160) for b in burst_batches)
    )
    total_slots = sum(max(b) * len(b) for b in burst_batches if b)
    total_real = sum(sum(b) for b in burst_batches if b)
    burst_waste_ratio = float((total_slots - total_real) / max(1, total_slots))
    burst_emitted = drain_queue_batches(burst, max_batch_size=4)
    burst_flush_ok = bool([r["id"] for b in burst_emitted for r in b] == [r["id"] for r in burst])

    return {
        "response_ids": [r["id"] for r in responses],
        "expected_ids": [r["id"] for r in requests],
        "seen_batch_tokens": seen_batches,
        "budget": budget,
        "packed_sizes": [len(b) for b in packed],
        "packed_token_sums": [sum(r["tokens"] for r in b) for b in packed],
        "flat_emitted": flat_emitted,
        "empty_responses": serve_requests([], fake_model),
        "burst_order_ok": burst_order_ok,
        "burst_budget_ok": burst_budget_ok,
        "burst_waste_ratio": burst_waste_ratio,
        "burst_flush_ok": burst_flush_ok,
        "burst_num_batches": len(burst_batches),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
