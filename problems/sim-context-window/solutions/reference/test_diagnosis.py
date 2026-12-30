from budget import TokenBudget
from tokens import message_tokens
from window import build_window

CHAT = [
    {"role": "system", "content": "never promise a refund"},
    {"role": "user", "content": "where is my order"},
    {"role": "assistant", "content": "let me check", "tool_call_ids": ["c1"]},
    {"role": "tool", "content": "order 81 shipped on monday", "tool_call_id": "c1"},
    {"role": "assistant", "content": "it shipped on monday"},
    {"role": "user", "content": "thanks a lot"},
]


def run_diagnosis():
    # Try every size, so that the cut falls at every possible place.
    for limit in range(25, 70):
        sent = build_window(CHAT, TokenBudget(limit, reserve=10))
        used = sum(message_tokens(m) for m in sent)
        assert used <= limit - 10, f"{used} tokens sent with a limit of {limit} and 10 reserved"
        assert CHAT[0] in sent, f"the system message is missing with a limit of {limit}"
        calls = {c for m in sent for c in m.get("tool_call_ids", [])}
        for m in sent:
            assert m["role"] != "tool" or m["tool_call_id"] in calls, f"tool result without its call with a limit of {limit}"


if __name__ == "__main__":
    run_diagnosis()
