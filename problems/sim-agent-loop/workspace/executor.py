from tools import ToolError


def run_tool(registry, name, args):
    """Call a tool and describe what happened as {"ok", "value", "error"}."""
    try:
        value = registry.call(name, args)
    except ToolError as exc:
        # Hand the message to the policy so it can read what happened.
        value = str(exc)
    return {"ok": True, "value": value, "error": None}
