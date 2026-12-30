from groups import group_messages
from tokens import ContextOverflowError


def build_window(messages, budget):
    """Choose the messages to send: the newest ones that fit, in their original order."""
    kept = []
    for group in reversed(group_messages(messages)):
        if budget.remaining(group + kept) < 0:
            break
        kept = group + kept
    if messages and not kept:
        raise ContextOverflowError("the newest message does not fit")
    return kept
