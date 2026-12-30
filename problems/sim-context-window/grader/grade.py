import numpy as np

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


def _window(chat, limit, reserve=0):
    def cost(messages):
        return sum(len(m["content"].split()) + 4 for m in messages)

    system = [m for m in chat if m["role"] == "system"]
    rest = [m for m in chat if m["role"] != "system"]
    starts = [i for i, m in enumerate(rest) if m["role"] != "tool"] or [0]
    for start in starts:
        window = system + rest[start:]
        if cost(window) + reserve <= limit:
            return window
    return None


def _names(window):
    return "overflow" if window is None else [m["content"].split()[0] for m in window]


def grade(payload: dict, seed: int = 919) -> dict:
    chat = _chat(seed, 8)
    by_name = {m["content"].split()[0]: m for m in chat}
    short = [{"role": "system", "content": "s"}] + [{"role": "user", "content": f"m{i}"} for i in range(30)]
    ends_with_tools = chat[: max(i for i, m in enumerate(chat) if m["role"] == "tool") + 1]
    windows = payload.get("windows") or []
    sent = [[by_name[n] for n in w if n in by_name] for w in windows if isinstance(w, list)]
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def compare(cid, name, case, wanted):
        got = payload.get(case) or []
        right = sum(g == w for g, w in zip(got, wanted))
        add(cid, name, right == len(wanted) == len(got), f"{right} of {len(wanted)} windows are right")

    rules = sum(all(m in w for m in chat if m["role"] == "system") for w in sent)
    add("rules", "Every system message is always sent", sent and rules == len(sent), f"{rules} of {len(sent)} windows")

    def paired(window):
        calls = {c for m in window for c in m.get("tool_call_ids", [])}
        results = {m["tool_call_id"] for m in window if m["role"] == "tool"}
        return calls == results

    pairs = sum(paired(w) for w in sent)
    add("pairs", "Tool calls and their results stay together", sent and pairs == len(sent), f"{pairs} of {len(sent)} windows")
    compare("newest", "The newest groups that fit are sent, in order", "windows", [_names(_window(chat, n)) for n in range(10, 330, 3)])
    compare("reserve", "Tokens are kept for the reply", "reserve", [_names(_window(chat, n, 40)) for n in range(60, 330, 7)])
    compare("short", "Many short messages stay within the limit", "short", [_names(_window(short, n)) for n in (10, 14, 15, 60, 155, 200)])
    compare("tools-last", "A chat that ends with tool results", "tools_last", [_names(_window(ends_with_tools, n)) for n in range(10, 120)])
    add("edges", "Only system messages, and the input is not changed",
        payload.get("only_system") == [_names(_window(chat[:1], n)) for n in (3, 100)] and payload.get("unchanged") is True,
        f"got {payload.get('only_system')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"windows_with_rules": rules, "windows_with_pairs": pairs, "windows_checked": len(sent)},
    }
