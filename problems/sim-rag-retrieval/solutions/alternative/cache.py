class QueryCache:
    """Bounded FIFO cache (alternative valid eviction policy)."""

    def __init__(self, max_size: int = 32):
        self.max_size = max(1, int(max_size))
        self._store: dict = {}
        self._order: list[str] = []

    def get(self, key: str):
        return self._store.get(key)

    def put(self, key: str, value) -> None:
        if key not in self._store:
            if len(self._store) >= self.max_size:
                oldest = self._order.pop(0)
                self._store.pop(oldest, None)
            self._order.append(key)
        self._store[key] = value

    def __len__(self) -> int:
        return len(self._store)
