import numpy as np


class BatchLoader:
    """Works out each batch from the number of batches given so far."""

    def __init__(self, n_rows, batch_size, seed):
        self.n_rows, self.batch_size, self.seed = n_rows, batch_size, seed
        self.given = 0

    def next_batch(self):
        epoch, index = divmod(self.given, self.n_rows // self.batch_size)
        order = np.random.default_rng([self.seed, epoch]).permutation(self.n_rows)
        self.given += 1
        return order[index * self.batch_size:(index + 1) * self.batch_size]

    def state_dict(self):
        return {"given": self.given}

    def load_state_dict(self, state):
        self.given = state["given"]
