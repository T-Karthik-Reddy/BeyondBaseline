import numpy as np


class Momentum:
    """SGD with momentum. Updates the weights in place."""

    def __init__(self, size, beta=0.9):
        self.beta = beta
        self.velocity = np.zeros(size)

    def update(self, weights, grad, lr):
        self.velocity *= self.beta
        self.velocity += grad
        weights -= lr * self.velocity

    def state_dict(self):
        return {"beta": self.beta, "velocity": self.velocity}

    def load_state_dict(self, state):
        self.beta = state["beta"]
        self.velocity = state["velocity"]
