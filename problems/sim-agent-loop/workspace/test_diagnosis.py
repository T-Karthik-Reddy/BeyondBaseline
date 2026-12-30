"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
from agent import run_agent
from scenarios import lookup_policy
from tools import ToolRegistry


def run_diagnosis():
    registry = ToolRegistry({"search": lambda query: "30 days"})
    result = run_agent(lookup_policy, registry)

    # This only covers the case where every tool works, so it misses all three bugs.
    assert result["status"] == "completed"
    assert result["answer"] == "30 days"


if __name__ == "__main__":
    run_diagnosis()
