"""Small scripted policies. A policy sees the trace so far and picks the next action."""


def lookup_policy(trace):
    if not trace:
        return {"type": "tool", "name": "search", "args": {"query": "refund window"}}
    return {"type": "finish", "answer": trace[-1]["value"]}


def paging_policy(trace):
    """Keeps asking for the next page and never finishes by itself."""
    return {"type": "tool", "name": "fetch", "args": {"page": len(trace) + 1}}


def fallback_policy(trace):
    """Tries the live tool first and uses the cache if that fails."""
    if not trace:
        return {"type": "tool", "name": "live_price", "args": {"sku": "A1"}}
    if not trace[-1]["ok"]:
        return {"type": "tool", "name": "cached_price", "args": {"sku": "A1"}}
    return {"type": "finish", "answer": trace[-1]["value"]}


def stuck_policy(trace):
    """Asks the same question forever, with its arguments in a different order each time."""
    pairs = [("city", "Pune"), ("unit", "C")]
    if len(trace) % 2:
        pairs.reverse()
    return {"type": "tool", "name": "weather", "args": dict(pairs)}
