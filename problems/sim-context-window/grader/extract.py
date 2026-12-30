import copy
import json
import numpy as np

from budget import TokenBudget
from tokens import ContextOverflowError
from window import build_window

WORDS = "order price refund ship cancel track pay invoice size color late early".split()


def _chat(seed, turns):
    """A random chat. Every message starts with its own number, so windows can be compared."""
    rng = np.random.default_rng([seed, turns])
    chat, calls = [], 0

    def say(role, longest, **extra):
        words = rng.choice(WORDS, size=int(rng.integers(1, longest + 1)))
        chat.append({"role": role, "content": " ".join([f"m{len(chat)}", *words]), **extra})

    say("system", 6)
    for turn in range(turns):
        say("user", 5)
        if turn == turns // 2:
            say("system", 3)
        if rng.random() < 0.6:
            ids = [f"c{calls + i}" for i in range(int(rng.integers(1, 4)))]
            calls += len(ids)
            say("assistant", 2, tool_call_ids=ids)
            for call in ids:
                say("tool", 8, tool_call_id=call)
        say("assistant", 6)
    return chat


def _sent(chat, limit, reserve=0):
    try:
        return [m["content"].split()[0] if m["content"] else "" for m in build_window(chat, TokenBudget(limit, reserve))]
    except ContextOverflowError:
        return "overflow"


def run_extract(seed: int = 919):
    chat = _chat(seed, 8)
    before = copy.deepcopy(chat)
    short = [{"role": "system", "content": "s"}] + [{"role": "user", "content": f"m{i}"} for i in range(30)]
    ends_with_tools = chat[: max(i for i, m in enumerate(chat) if m["role"] == "tool") + 1]
    return {
        "windows": [_sent(chat, limit) for limit in range(10, 330, 3)],
        "reserve": [_sent(chat, limit, reserve=40) for limit in range(60, 330, 7)],
        "short": [_sent(short, limit) for limit in (10, 14, 15, 60, 155, 200)],
        "tools_last": [_sent(ends_with_tools, limit) for limit in range(10, 120)],
        "only_system": [_sent(chat[:1], limit) for limit in (3, 100)],
        "unchanged": chat == before,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
