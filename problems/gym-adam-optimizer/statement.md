# Adam Optimizer (with Bias Correction)

Implement the `Adam` optimizer class from scratch using **NumPy** only:

```python
class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8): ...
    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray: ...
```

On each call to `step(params, grads)` (incrementing step counter `t = 1, 2, ...`):
```text
m     = beta1 * m + (1 - beta1) * grads
v     = beta2 * v + (1 - beta2) * (grads ** 2)
m_hat = m / (1 - beta1 ** t)
v_hat = v / (1 - beta2 ** t)
new_p = params - lr * m_hat / (sqrt(v_hat) + eps)
```
Return `new_p` without mutating the caller's `params` array in place.
