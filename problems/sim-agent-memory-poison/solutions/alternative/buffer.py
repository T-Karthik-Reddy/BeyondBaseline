from __future__ import annotations

from collections import deque


class ShortTermBuffer:
    def __init__(self, max_items: int = 5, ttl_turns: int = 3) -> None:
        self.max_items = max_items
        self.ttl_turns = ttl_turns
        self._items: deque[dict] = deque()

    def add(self, turn: int, tool: str, content: str, ok: bool = True) -> None:
        if not ok:
            return
        self._items.append({"turn": turn, "tool": tool, "content": content, "ok": True})
        self._prune(turn)

    def _prune(self, current_turn: int) -> None:
        kept = [it for it in self._items if current_turn - it["turn"] <= self.ttl_turns]
        self._items = deque(kept[-self.max_items:])

    def active(self, current_turn: int) -> list[dict]:
        self._prune(current_turn)
        return list(self._items)
