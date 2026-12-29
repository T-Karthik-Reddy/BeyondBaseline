import numpy as np


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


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
        self.training = False
        return self

    def _dropout(self, x: np.ndarray, rng: np.random.Generator | None):
        if not self.training or self.dropout_p <= 0.0:
            return x, None
        gen = rng if rng is not None else np.random.default_rng(0)
        keep = 1.0 - self.dropout_p
        mask = np.where(gen.random(x.shape) < keep, 1.0 / keep, 0.0)
        return x * mask, mask

    def forward(self, X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        h = np.maximum(0.0, np.einsum("bi,ih->bh", X, self.params["W1"]) + self.params["b1"])
        h_drop, _ = self._dropout(h, rng)
        return np.einsum("bh,hc->bc", h_drop, self.params["W2"]) + self.params["b2"]

    def predict_proba(self, X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        return _stable_softmax(self.forward(X, rng=rng))

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        n = X.shape[0]
        h_pre = np.einsum("bi,ih->bh", X, self.params["W1"]) + self.params["b1"]
        h = np.maximum(0.0, h_pre)
        h_drop, mask = self._dropout(h, rng)
        logits = np.einsum("bh,hc->bc", h_drop, self.params["W2"]) + self.params["b2"]
        probs = _stable_softmax(logits)

        one_hot = np.eye(logits.shape[1], dtype=np.float64)[y]
        loss = float(-np.sum(one_hot * np.log(np.clip(probs, 1e-12, 1.0))) / n)

        dlogits = (probs - one_hot) / float(n)
        dW2 = np.einsum("bh,bc->hc", h_drop, dlogits)
        db2 = dlogits.sum(axis=0)
        dh_drop = np.einsum("bc,hc->bh", dlogits, self.params["W2"])
        dh = dh_drop if mask is None else dh_drop * mask
        dh_pre = np.where(h_pre > 0.0, dh, 0.0)
        dW1 = np.einsum("bi,bh->ih", X, dh_pre)
        db1 = dh_pre.sum(axis=0)
        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
