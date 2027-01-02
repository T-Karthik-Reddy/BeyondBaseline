# Editorial: Vectorized Bounding-Box IoU Matrix

## Core Intuition & Math

Intersection over Union (IoU), the Jaccard index for axis-aligned rectangles, measures spatial overlap between boxes `A` and `B` independent of scale:

`IoU(A, B) = area(A ∩ B) / area(A ∪ B)`

By inclusion–exclusion, `area(A ∪ B) = area(A) + area(B) − area(A ∩ B)`. In corner coordinates `[x1, y1, x2, y2]`, two boxes overlap along x only when `max(x1_a, x1_b) < min(x2_a, x2_b)`, and identically along y. Clamping width and height differences at `0.0` collapses disjoint boxes to zero intersection without branching.

## Algorithm Walkthrough

Instead of nested Python loops, `iou_matrix` uses NumPy broadcasting across all `N × M` pairs:

1. **Broadcast intersection corners:** `boxes_a[:, None, :]` has shape `(N, 1, 4)` and `boxes_b[None, :, :]` has `(1, M, 4)`. Applying `np.maximum` to `x1, y1` and `np.minimum` to `x2, y2` produces four `(N, M)` intersection bound arrays.
2. **Intersection area:** `inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)` returns `0.0` for disjoint or edge-touching boxes.
3. **Individual areas:** Compute `area_a` (`(N,)`) and `area_b` (`(M,)`) using the same `np.maximum(0.0, ...)` guard so degenerate or inverted boxes contribute zero area.
4. **Union and safe division:** Compute `union = area_a[:, None] + area_b[None, :] - inter`, then `np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)`.

## Complexity

- **Time:** `O(N × M)` vectorized elementwise operations.
- **Space:** `O(N × M)` for intermediate `(N, M)` arrays and the output matrix.

## Edge Cases & Numerical Pitfalls

- **Empty inputs (`N = 0` or `M = 0`):** Broadcasting preserves zero-length dimensions, returning `(0, M)` or `(N, 0)` automatically.
- **Eager evaluation in `np.where`:** NumPy evaluates both branches before masking. `np.maximum(union, 1e-12)` prevents divide-by-zero warnings and `0.0 / 0.0 = NaN`.
- **Inverted boxes (`x2 < x1` or `y2 < y1`):** Clamping widths and heights at `0.0` stops two negative dimensions from multiplying into a fake positive area.

## Production Lessons

In object detection (anchor matching, NMS, mAP), `N × M` float64 tensors grow rapidly: `100,000` anchors by `100` ground-truth boxes allocates ~80 MB per intermediate array. Production detectors use `float32`, fused C++/CUDA kernels (`torchvision.ops.box_iou`), or row chunking to stay in cache. Also verify coordinate conventions: pixel-inclusive boxes add `+ 1` to width and height, whereas continuous boxes do not.
