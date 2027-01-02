# Editorial: Box IoU & Non-Maximum Suppression

Object detectors emit many overlapping boxes per object. Non-Maximum Suppression (NMS) greedily removes duplicates while retaining the highest-scoring box for each detection.

## Core Math and Intuition

For axis-aligned boxes `[x1, y1, x2, y2]` (`x2 ≥ x1`, `y2 ≥ y1`):

```text
w     = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
h     = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
inter = w · h
union = area(a) + area(b) - inter
IoU   = inter / union   (0 if union == 0)
```

NMS repeatedly picks the highest-scoring remaining box (breaking ties by lowest index), appends it to `keep`, and discards remaining boxes whose IoU with it is strictly greater than `iou_threshold`. Suppressed boxes never suppress other boxes.

## Solution Walkthrough

- `box_iou(a, b)` casts inputs to `float64` with `.reshape(-1, 4)` so empty `(0, 4)` arrays work cleanly. Broadcasting `(N, 1, 2)` against `(1, M, 2)` computes clipped intersection, areas, and `union`; `np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)` prevents division-by-zero warnings on zero-area boxes.
- `nms(boxes, scores, iou_threshold)` sorts with `np.argsort(-scores, kind="stable")` so ties favor lower indices. Each iteration pops `best = left[0]`, appends it to `keep`, and retains indices with `IoU <= iou_threshold`.
- `batched_nms(boxes, scores, classes, iou_threshold)` runs `nms` per unique class, marks survivors in a boolean mask `kept`, and outputs `order[kept[order]]` using a globally stable descending score sort.

The alternative checks each candidate in score order against already-kept boxes of the same class in Python—simpler memory use, but slower due to loop overhead.

## Complexity

`box_iou` takes `O(N · M)` time and memory. `nms` costs `O(N log N)` to sort plus `O(N · K)` IoU checks (`O(N²)` worst case for `K` kept boxes). `batched_nms` adds one global `O(N log N)` sort.

## Edge Cases and Pitfalls

- **Chain suppression bug:** For collinear boxes `A, B, C` where only neighbors overlap, keeping `A` removes `B`, so `C` must survive. Filtering against *all* higher-scoring boxes in one pass wrongly drops `C`.
- **Unclipped overlaps:** Two boxes disjoint on both axes produce negative width and height whose product is falsely positive.
- **Coordinate-offset trick:** Shifting classes via `boxes + classes * offset` fails with negative coordinates if `offset` uses `max(boxes)` instead of `max(boxes) - min(boxes)`.
- **Empty inputs & zero area:** Reshaping to `(-1, 4)` and guarding `union > 0` handle both.

## Production Lessons

Hard NMS drops real overlapping objects in dense crowds. Production detectors often use Soft-NMS (decaying scores instead of deleting boxes), Weighted Boxes Fusion, or end-to-end detectors like DETR that avoid duplicate predictions during training.
