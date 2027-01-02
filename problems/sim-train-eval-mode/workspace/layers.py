import numpy as np


class BatchNorm1d:
    """Minimal 1D Batch Normalization layer with running statistics."""

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5):
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.gamma = np.ones(num_features, dtype=np.float64)
        self.beta = np.zeros(num_features, dtype=np.float64)
        self.running_mean = np.zeros(num_features, dtype=np.float64)
        self.running_var = np.ones(num_features, dtype=np.float64)
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)

        # BUG: running statistics are mutated even when self.training is False.
        self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * batch_mean
        self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * batch_var

        if self.training:
            mean, var = batch_mean, batch_var
        else:
            mean, var = self.running_mean, self.running_var

        x_hat = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


class Dropout:
    """Inverted dropout layer."""

    def __init__(self, rate: float = 0.2, seed: int = 0):
        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if not self.training or self.rate <= 0.0:
            return x
        keep_prob = 1.0 - self.rate
        mask = (self.rng.random(x.shape) < keep_prob).astype(np.float64)
        return x * mask / keep_prob


class SimpleMLP:
    """Two-layer MLP with BatchNorm1d and Dropout."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout_rate: float = 0.3, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.bn1 = BatchNorm1d(hidden_dim)
        self.drop = Dropout(rate=dropout_rate, seed=seed + 1)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / (hidden_dim + out_dim)), size=(hidden_dim, out_dim))
        self.b2 = np.zeros(out_dim, dtype=np.float64)
        self.training = True

    def layers(self):
        return [self.bn1, self.drop]

    def train(self):
        self.training = True
        for layer in self.layers():
            layer.training = True
        return self

    def eval(self):
        self.training = False
        for layer in self.layers():
            layer.training = False
        return self

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64) @ self.w1 + self.b1
        h = self.bn1.forward(h)
        h = np.maximum(0.0, h)
        h = self.drop.forward(h)
        return h @ self.w2 + self.b2
