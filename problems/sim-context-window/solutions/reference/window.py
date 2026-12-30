from groups import group_messages
from tokens import ContextOverflowError


def build_window(messages, budget):
    """Choose the messages to send: all system messages, then the newest groups that fit."""
    system = [m for m in messages if m["role"] == "system"]
    groups = group_messages([m for m in messages if m["role"] != "system"])
    kept = []
    for group in reversed(groups):
        if budget.remaining(system + group + kept) < 0:
            break
        kept = group + kept
    if budget.remaining(system) < 0 or (groups and not kept):
        raise ContextOverflowError("the system messages and the newest group do not fit")
    return system + kept
