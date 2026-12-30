import json

from agent import run_agent
from tools import RunawayAgentError, ToolError, ToolRegistry


def _down(**_):
    raise ToolError("timeout")


def _tool(name, **args):
    return {"type": "tool", "name": name, "args": args}


def _finish(answer):
    return {"type": "finish", "answer": answer}


def _run(policy, tools, **limits):
    registry = ToolRegistry(tools)
    try:
        result = run_agent(policy, registry, **limits)
    except RunawayAgentError:
        return {"status": "runaway", "answer": None, "calls": len(registry.calls), "steps": None, "last": None}
    trace = result.get("trace") or []
    return {
        "status": result.get("status"),
        "answer": result.get("answer"),
        "steps": result.get("steps"),
        "calls": len(registry.calls),
        "last": {k: trace[-1].get(k) for k in ("ok", "value", "error")} if trace else None,
    }


def run_extract(seed: int = 707):
    budget = 3 + seed % 4

    def paging(trace):
        return _tool("fetch", page=len(trace) + 1)

    def fallback(trace):
        if not trace:
            return _tool("live", sku="B7")
        return _finish(trace[-1]["value"]) if trace[-1]["ok"] else _tool("cache", sku="B7")

    def stuck(trace):
        return _tool("weather", **(dict(a=1, b=2) if len(trace) % 2 else dict(b=2, a=1)))

    def alternating(trace):
        return _tool("weather", a=len(trace) % 2, b=0)

    def one_call(trace):
        return _finish("done") if trace else _tool("count")

    return {
        "budget": budget,
        "happy": _run(lambda t: _finish(t[-1]["value"]) if t else _tool("search", q="x"), {"search": lambda q: "30 days"}),
        "always_failing": _run(paging, {"fetch": _down}, max_steps=budget),
        "always_working": _run(paging, {"fetch": lambda page: page}, max_steps=budget),
        "fallback": _run(fallback, {"live": _down, "cache": lambda sku: 1299}),
        "failure_record": _run(lambda t: _finish(None) if t else _tool("live"), {"live": _down}),
        "empty_value": _run(one_call, {"count": lambda: 0}),
        "stuck": _run(stuck, {"weather": lambda a, b: "sun"}, max_steps=12, max_repeats=3),
        "stuck_failing": _run(stuck, {"weather": _down}, max_steps=12, max_repeats=3),
        "alternating": _run(alternating, {"weather": lambda a, b: "sun"}, max_steps=12, max_repeats=2),
        "second_run": [_run(one_call, {"count": lambda: 5}, max_repeats=1)["status"] for _ in range(3)],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
