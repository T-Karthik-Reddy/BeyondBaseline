import numpy as np


class Adam:
    """Alternative formulation using folded effective step size alpha_t."""

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = None
        self.v = None

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        p = np.array(params, dtype=np.float64, copy=True)
        g = np.asarray(grads, dtype=np.float64)
        if self.m is None:
            self.m = np.zeros_like(p)
            self.v = np.zeros_like(p)
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * np.square(g)
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        step_size = self.lr * (np.sqrt(bc2) / bc1)
        eps_scaled = self.eps * np.sqrt(bc2)
        return p - step_size * self.m / (np.sqrt(self.v) + eps_scaled)
