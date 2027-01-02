# Global L2 Gradient Norm Clipping

Implement `clip_grad_norm(grads, max_norm)` returning `(clipped_grads, total_norm)`.
- Compute global L2 norm across **all** arrays in `grads`: `sqrt(sum_g sum(g^2))`.
- If `total_norm > max_norm`, scale every gradient uniformly by `max_norm / (total_norm + 1e-6)` to preserve direction. Otherwise return the gradients unchanged.
- Return new arrays. Do not modify the ones in `grads`.
