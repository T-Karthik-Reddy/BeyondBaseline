from tokens import OVERHEAD


class TokenBudget:
    def __init__(self, limit, reserve=0):
        self.limit = limit
        self.reserve = reserve

    def remaining(self, messages):
        words = sum(len(m["content"].split()) for m in messages)
        return self.limit - self.reserve - words - OVERHEAD * len(messages)
