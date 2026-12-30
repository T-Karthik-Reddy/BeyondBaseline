"""Token counting. One word is one token here. This file is correct; do not change it."""

OVERHEAD = 4  # the role and the separators around each message


class ContextOverflowError(ValueError):
    """Even the smallest valid window does not fit."""


def message_tokens(message):
    return len(message["content"].split()) + OVERHEAD
