from __future__ import annotations


class ShortTermBuffer:
    """Stores recent successful tool observations with a turn-based TTL."""

    def __init__(self, max_items: int = 5, ttl_turns: int = 3) -> None:
        self.max_items = max_items
        self.ttl_turns = ttl_turns
        self._items: list[dict] = []

    def add(self, turn: int, tool: str, content: str, ok: bool = True) -> None:
        # BUG 1: accepts failed observations and never evicts expired or excess entries.
        self._items.append({"turn": turn, "tool": tool, "content": content, "ok": ok})

    def active(self, current_turn: int) -> list[dict]:
        return list(self._items)
