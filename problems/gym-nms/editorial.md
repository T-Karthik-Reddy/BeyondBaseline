# Editorial: Box IoU & Non-Maximum Suppression

NMS is greedy: sort by score, keep the first box, drop what overlaps it too much, repeat.

## Common mistakes
- **Letting removed boxes remove others.** In a row of boxes A, B, C where only neighbours overlap, the right answer keeps A and C. Computing "does any higher-scoring box overlap me?" in one step wrongly drops C.
- **Forgetting to clip the overlap at zero.** Boxes that are apart on both axes then get a positive overlap.
- **Ignoring the class.** A person riding a bicycle overlaps the bicycle almost completely. Both are correct detections.

## The offset trick
Libraries often run one NMS for all classes by moving each class to its own area of the plane: `boxes + classes * offset`. The offset must be larger than the full range of the coordinates. Using only the largest coordinate fails when some coordinates are negative.

## Limits
NMS assumes that a strong overlap means a duplicate. In a crowd this drops real people. Soft-NMS lowers scores instead of removing boxes, and detectors such as DETR learn to avoid duplicates.
