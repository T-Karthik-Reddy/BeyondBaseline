from collections import Counter


class LoopGuard:
    def __init__(self, max_repeats=2):
        self.max_repeats = max_repeats
        self.counts = Counter()

    def allow(self, step, name, args):
        key = (name, tuple(sorted((k, repr(v)) for k, v in args.items())))
        if self.counts[key] >= self.max_repeats:
            return False
        self.counts[key] += 1
        return True
