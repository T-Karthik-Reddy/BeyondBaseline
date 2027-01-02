# Vectorized Bounding-Box IoU Matrix

Implement `iou_matrix(boxes_a, boxes_b)` returning shape `(N, M)` where `boxes_a` has shape `(N, 4)` and `boxes_b` has shape `(M, 4)` in `[x1, y1, x2, y2]` format. Return `0.0` when union is zero. `N` can be `0`.
