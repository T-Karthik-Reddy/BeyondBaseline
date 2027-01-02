from __future__ import annotations


class MemoryStore:
    """Multi-tenant memory store keyed by user_id."""

    def __init__(self) -> None:
        self._records: list[dict] = []

    def save(self, user_id: str, text: str, tag: str = "note") -> None:
        self._records.append({"user_id": user_id, "text": text, "tag": tag})

    def search(self, user_id: str, query: str, limit: int = 5) -> list[dict]:
        terms = set(query.lower().split())
        scored: list[tuple[int, dict]] = []
        for rec in self._records:
            # BUG 3: omits tenant filter (rec["user_id"] == user_id), leaking cross-user memories.
            words = set(rec["text"].lower().split())
            overlap = len(terms & words)
            if overlap > 0 or not terms:
                scored.append((overlap, rec))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["text"]))
        return [rec for _, rec in scored[:limit]]
