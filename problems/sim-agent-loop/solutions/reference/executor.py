from tools import ToolError


def run_tool(registry, name, args):
    """Call a tool and describe what happened as {"ok", "value", "error"}."""
    try:
        value = registry.call(name, args)
    except ToolError as exc:
        return {"ok": False, "value": None, "error": str(exc)}
    return {"ok": True, "value": value, "error": None}
