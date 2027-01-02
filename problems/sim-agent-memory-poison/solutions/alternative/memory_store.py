from __future__ import annotations


class MemoryStore:
    def __init__(self) -> None:
        self._by_user: dict[str, list[dict]] = {}

    def save(self, user_id: str, text: str, tag: str = "note") -> None:
        self._by_user.setdefault(user_id, []).append({"user_id": user_id, "text": text, "tag": tag})

    def search(self, user_id: str, query: str, limit: int = 5) -> list[dict]:
        terms = set(query.lower().split())
        records = self._by_user.get(user_id, [])
        scored = []
        for rec in records:
            overlap = len(terms & set(rec["text"].lower().split()))
            if overlap > 0 or not terms:
                scored.append((overlap, rec))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["text"]))
        return [r for _, r in scored[:limit]]
