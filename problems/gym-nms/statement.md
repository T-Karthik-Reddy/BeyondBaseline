# Box IoU & Non-Maximum Suppression

An object detector returns many overlapping boxes for the same object. Implement the step that keeps the best one, with **NumPy** only.

Boxes are `[x1, y1, x2, y2]` with `x2 ≥ x1` and `y2 ≥ y1`. Coordinates can be negative.

## `box_iou(a, b)`
Takes shapes `(N, 4)` and `(M, 4)`, and returns the `(N, M)` matrix of intersection over union. If the union is zero, the IoU is `0`.

## `nms(boxes, scores, iou_threshold)`
1. Take the remaining box with the highest score and keep it. If scores are equal, take the lower index.
2. Remove every remaining box whose IoU with it is **greater than** `iou_threshold`.
3. Repeat until no boxes remain.

Return an integer array with the kept indices, in the order they were kept.

## `batched_nms(boxes, scores, classes, iou_threshold)`
The same, but a box can only remove boxes of **its own class**. Return the kept indices of all classes together, from the highest score to the lowest. If scores are equal, the lower index comes first.

All three functions must accept zero boxes.
