"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
from budget import TokenBudget
from window import build_window


def run_diagnosis():
    chat = [
        {"role": "system", "content": "never promise a refund"},
        {"role": "user", "content": "where is my order"},
        {"role": "assistant", "content": "let me check", "tool_call_ids": ["c1"]},
        {"role": "tool", "content": "order 81 shipped on monday", "tool_call_id": "c1"},
        {"role": "assistant", "content": "it shipped on monday"},
    ]

    # Everything fits, so nothing is trimmed. This misses all three bugs.
    assert build_window(chat, TokenBudget(limit=1000)) == chat


if __name__ == "__main__":
    run_diagnosis()
