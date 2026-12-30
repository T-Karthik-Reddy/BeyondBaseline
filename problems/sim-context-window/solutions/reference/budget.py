from tokens import message_tokens


class TokenBudget:
    """How many tokens a request may use, after keeping some for the reply."""

    def __init__(self, limit, reserve=0):
        self.limit = limit
        self.reserve = reserve

    def remaining(self, messages):
        """Tokens left after sending these messages. Negative means they do not fit."""
        used = sum(message_tokens(m) for m in messages)
        return self.limit - self.reserve - used
