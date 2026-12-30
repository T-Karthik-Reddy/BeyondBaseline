import numpy as np


class BatchLoader:
    """Gives shuffled mini-batches of row numbers, with a new order in every epoch."""

    def __init__(self, n_rows, batch_size, seed):
        self.n_rows = n_rows
        self.batch_size = batch_size
        self.seed = seed
        self._start_epoch(0)

    def _start_epoch(self, epoch):
        self.epoch = epoch
        self.cursor = 0
        self.order = np.random.default_rng([self.seed, epoch]).permutation(self.n_rows)

    def next_batch(self):
        if self.cursor + self.batch_size > self.n_rows:
            self._start_epoch(self.epoch + 1)
        rows = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return rows

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state):
        # The order depends only on the seed and the epoch, so it can be rebuilt.
        self._start_epoch(state["epoch"])
        self.cursor = state["cursor"]
