## Hint 1
Normalize rows via `arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)`.
## Hint 2
Compute `sim = q_norm @ d_norm.T` and use `np.argsort(-sim, axis=1)[:, :k]`.
