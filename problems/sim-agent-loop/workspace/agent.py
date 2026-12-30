from executor import run_tool
from guard import LoopGuard


def run_agent(policy, registry, max_steps=8, max_repeats=2):
    """Run a policy until it finishes or a safety limit stops it.

    policy(trace) returns {"type": "tool", "name", "args"} or {"type": "finish", "answer"}.
    """
    guard = LoopGuard(max_repeats)
    trace = []
    steps = 0
    while steps < max_steps:
        action = policy(trace)
        if action["type"] == "finish":
            return {"status": "completed", "answer": action["answer"], "steps": steps, "trace": trace}
        name, args = action["name"], action["args"]
        if not guard.allow(len(trace), name, args):
            return {"status": "repeated_call", "answer": None, "steps": steps, "trace": trace}
        result = run_tool(registry, name, args)
        trace.append({"name": name, "args": args, **result})
        if result["ok"]:
            steps += 1
    return {"status": "step_limit", "answer": None, "steps": steps, "trace": trace}
