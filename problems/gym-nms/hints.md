## Hint 1: Conceptual
Only a **kept** box can remove others. If A removes B, then B cannot remove C, even if B and C overlap.

## Hint 2: Diagnostic
Two boxes that do not touch have a negative overlap width or height. Two negative numbers multiply to a positive area, so set each side to at least zero before you multiply.

## Hint 3: Implementation
- Broadcast with `np.maximum(a[:, None, :2], b[None, :, :2])` and `np.minimum(a[:, None, 2:], b[None, :, 2:])`.
- `np.argsort(-scores, kind="stable")` puts the lower index first when scores are equal.
- For `batched_nms`, run `nms` on each class, map the results back to the original indices, then sort them by score.
