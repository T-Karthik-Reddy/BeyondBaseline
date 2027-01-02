from __future__ import annotations

from collections import deque


class RequestQueue:
    def __init__(self, max_batch_size: int = 4) -> None:
        self.max_batch_size = max_batch_size
        self._buf: deque[dict] = deque()

    def enqueue(self, req: dict) -> list[dict] | None:
        self._buf.append(req)
        if len(self._buf) >= self.max_batch_size:
            return [self._buf.popleft() for _ in range(self.max_batch_size)]
        return None

    def flush(self) -> list[dict] | None:
        if not self._buf:
            return None
        out = list(self._buf)
        self._buf.clear()
        return out
