from __future__ import annotations


class ShortTermBuffer:
    """Stores recent successful tool observations with a turn-based TTL."""

    def __init__(self, max_items: int = 5, ttl_turns: int = 3) -> None:
        self.max_items = max_items
        self.ttl_turns = ttl_turns
        self._items: list[dict] = []

    def add(self, turn: int, tool: str, content: str, ok: bool = True) -> None:
        if not ok:
            return
        self._items = [
            it for it in self._items if (turn - it["turn"]) <= self.ttl_turns
        ]
        self._items.append({"turn": turn, "tool": tool, "content": content, "ok": True})
        if len(self._items) > self.max_items:
            self._items = self._items[-self.max_items:]

    def active(self, current_turn: int) -> list[dict]:
        self._items = [
            it for it in self._items
            if it.get("ok") and (current_turn - it["turn"]) <= self.ttl_turns
        ]
        if len(self._items) > self.max_items:
            self._items = self._items[-self.max_items:]
        return list(self._items)
