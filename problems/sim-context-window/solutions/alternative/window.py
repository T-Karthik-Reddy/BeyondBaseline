from groups import group_messages
from tokens import ContextOverflowError


def build_window(messages, budget):
    system, chat = [], []
    for message in messages:
        (system if message["role"] == "system" else chat).append(message)
    groups = group_messages(chat)
    # Drop the oldest group until the rest fits, but never the newest one.
    for start in range(max(1, len(groups))):
        window = system + [m for group in groups[start:] for m in group]
        if budget.remaining(window) >= 0:
            return window
    raise ContextOverflowError("too long")
