import json


class LoopGuard:
    """Stops an agent from making the same tool call again and again."""

    def __init__(self, max_repeats=2):
        self.max_repeats = max_repeats
        self.seen = {}

    def allow(self, step, name, args):
        key = json.dumps([step, name, args], sort_keys=True, default=str)
        self.seen[key] = self.seen.get(key, 0) + 1
        return self.seen[key] <= self.max_repeats
