import numpy as np

from loader import BatchLoader
from optimizer import Momentum
from schedule import learning_rate


class Trainer:
    """Linear regression with mini-batches."""

    def __init__(self, X, y, batch_size=8, seed=0):
        self.X, self.y = X, y
        self.weights = np.zeros(X.shape[1])
        self.optimizer = Momentum(X.shape[1])
        self.loader = BatchLoader(len(X), batch_size, seed)
        self.step = 0
        self.history = []

    def train(self, n_steps):
        for _ in range(n_steps):
            lr = learning_rate(self.step)
            rows = self.loader.next_batch()
            error = self.X[rows] @ self.weights - self.y[rows]
            grad = 2 * self.X[rows].T @ error / len(rows)
            self.optimizer.update(self.weights, grad, lr)
            self.history.append({"step": self.step, "lr": lr, "rows": rows.tolist()})
            self.step += 1
        return self
