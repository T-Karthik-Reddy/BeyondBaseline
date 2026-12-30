from agent import run_agent
from scenarios import fallback_policy, paging_policy, stuck_policy
from tools import ToolError, ToolRegistry


def _down(**_):
    raise ToolError("timeout")


def run_diagnosis():
    # Failed calls must use up the step budget.
    registry = ToolRegistry({"fetch": _down})
    result = run_agent(paging_policy, registry, max_steps=5)
    assert result["status"] == "step_limit" and len(registry.calls) == 5, "failed calls did not count as steps"

    # A failed call must be reported as a failure, so the policy can recover.
    registry = ToolRegistry({"live_price": _down, "cached_price": lambda sku: 42})
    result = run_agent(fallback_policy, registry)
    assert result["answer"] == 42, f"the agent answered {result['answer']!r} instead of using the fallback"

    # The same call must be recognised at any step.
    registry = ToolRegistry({"weather": lambda city, unit: "cloudy"})
    result = run_agent(stuck_policy, registry, max_steps=8, max_repeats=2)
    assert result["status"] == "repeated_call" and len(registry.calls) == 2, "repeated calls were not stopped"


if __name__ == "__main__":
    run_diagnosis()
