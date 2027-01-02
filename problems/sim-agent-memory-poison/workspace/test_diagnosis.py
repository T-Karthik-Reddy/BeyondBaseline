from __future__ import annotations

from buffer import ShortTermBuffer
from memory_store import MemoryStore
from prompt_builder import build_messages


def run_diagnosis() -> None:
    """Smoke check that passes on the clean repo.

    TODO: Strengthen this test to catch:
      1. Stale/failed observations remaining in ShortTermBuffer
      2. Untrusted tool output leaking into the system role message
      3. Cross-tenant memory leakage when searching MemoryStore
    """
    buf = ShortTermBuffer(max_items=3, ttl_turns=2)
    buf.add(turn=1, tool="lookup", content="order shipped", ok=True)
    assert len(buf.active(current_turn=1)) == 1

    store = MemoryStore()
    store.save("alice", "alice prefers email updates")
    res = store.search("alice", "email")
    assert len(res) == 1 and res[0]["user_id"] == "alice"

    msgs = build_messages("Where is my order?", [], res)
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
