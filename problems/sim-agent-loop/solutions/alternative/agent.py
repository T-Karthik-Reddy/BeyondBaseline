from executor import run_tool
from guard import LoopGuard


def run_agent(policy, registry, max_steps=8, max_repeats=2):
    guard = LoopGuard(max_repeats)
    trace = []

    def stop(status, answer=None):
        return {"status": status, "answer": answer, "steps": len(trace), "trace": trace}

    for step in range(max_steps):
        action = policy(trace)
        if action["type"] == "finish":
            return stop("completed", action["answer"])
        if not guard.allow(step, action["name"], action["args"]):
            return stop("repeated_call")
        outcome = run_tool(registry, action["name"], action["args"])
        trace.append({"name": action["name"], "args": action["args"], **outcome})
    return stop("step_limit")
