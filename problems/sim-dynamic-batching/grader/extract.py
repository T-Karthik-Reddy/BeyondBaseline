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

    return {
        "response_ids": [r["id"] for r in responses],
        "expected_ids": [r["id"] for r in requests],
        "seen_batch_tokens": seen_batches,
        "budget": budget,
        "packed_sizes": [len(b) for b in packed],
        "packed_token_sums": [sum(r["tokens"] for r in b) for b in packed],
        "flat_emitted": flat_emitted,
        "empty_responses": serve_requests([], fake_model),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
