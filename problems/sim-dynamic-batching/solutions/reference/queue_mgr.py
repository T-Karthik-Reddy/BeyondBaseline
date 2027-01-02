from __future__ import annotations


class RequestQueue:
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
        if not self._pending:
            return None
        tail = list(self._pending)
        self._pending.clear()
        return tail
