from __future__ import annotations


class RequestQueue:
    """Collects incoming requests and emits full batches, flushing any remainder on close."""

    def __init__(self, max_batch_size: int = 4) -> None:
        self.max_batch_size = max_batch_size
        self._pending: list[dict] = []

    def enqueue(self, req: dict) -> list[dict] | None:
        self._pending.append(req)
        if len(self._pending) >= self.max_batch_size:
            batch = self._pending[:self.max_batch_size]
            self._pending = self._pending[self.max_batch_size:]
            return batch
        return None

    def flush(self) -> list[dict] | None:
        # BUG 2: clears the pending buffer and drops the trailing partial batch.
        self._pending.clear()
        return None
