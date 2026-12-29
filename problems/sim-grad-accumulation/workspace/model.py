import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class MLPClassifier:
    def __init__(
        self,
        in_dim: int = 12,
        hidden_dim: int = 32,
        num_classes: int = 3,
        dropout_p: float = 0.25,
        seed: int = 808,
    ):
        rng = np.random.default_rng(seed)
        self.dropout_p = float(dropout_p)
        self.training = True
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes)),
            "b2": np.zeros(num_classes, dtype=np.float64),
        }

    def train(self) -> "MLPClassifier":
        self.training = True
        return self

    def eval(self) -> "MLPClassifier":
        # BUG: eval() fails to disable training mode, leaving dropout active at eval time!
        return self

    def forward(self, X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        h_pre = X @ self.params["W1"] + self.params["b1"]
        h = np.maximum(0.0, h_pre)
        if self.training and self.dropout_p > 0.0:
            gen = rng if rng is not None else np.random.default_rng(0)
            keep_prob = 1.0 - self.dropout_p
            mask = (gen.random(h.shape) < keep_prob).astype(np.float64) / keep_prob
            h = h * mask
        return h @ self.params["W2"] + self.params["b2"]

    def predict_proba(self, X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        return _softmax(self.forward(X, rng=rng))

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        n = len(X)
        h_pre = X @ self.params["W1"] + self.params["b1"]
        h = np.maximum(0.0, h_pre)
        mask = None
        if self.training and self.dropout_p > 0.0:
            gen = rng if rng is not None else np.random.default_rng(0)
            keep_prob = 1.0 - self.dropout_p
            mask = (gen.random(h.shape) < keep_prob).astype(np.float64) / keep_prob
            h_drop = h * mask
        else:
            h_drop = h

        logits = h_drop @ self.params["W2"] + self.params["b2"]
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))))

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= float(n)

        dW2 = h_drop.T @ dlogits
        db2 = np.sum(dlogits, axis=0)
        dh_drop = dlogits @ self.params["W2"].T
        dh = dh_drop * mask if mask is not None else dh_drop
        dh_pre = dh * (h_pre > 0.0)
        dW1 = X.T @ dh_pre
        db1 = np.sum(dh_pre, axis=0)

        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
