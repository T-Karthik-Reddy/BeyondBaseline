from tools import ToolError


def run_tool(registry, name, args):
    outcome = {"ok": False, "value": None, "error": None}
    try:
        outcome["value"] = registry.call(name, args)
        outcome["ok"] = True
    except ToolError as exc:
        outcome["error"] = str(exc)
    return outcome
