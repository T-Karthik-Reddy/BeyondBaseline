class QueryCache:
    """In-memory query result cache."""

    def __init__(self, max_size: int = 32):
        self.max_size = max_size
        self._store: dict = {}

    def get(self, key: str):
        return self._store.get(key)

    def put(self, key: str, value) -> None:
        # BUG: cache grows without bound — never evicts old entries!
        self._store[key] = value

    def __len__(self) -> int:
        return len(self._store)
