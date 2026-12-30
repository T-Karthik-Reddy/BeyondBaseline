## Hint 1: Storage
Full vectors need `images × 512 × 4` bytes. In memory, each image costs only `64 + 8` bytes.

## Hint 2: Work per query
Clusters have about the same size, so a query scans the share `64 / 65,536` of all codes. For re-ranking, one query reads `200` full vectors of 2,048 bytes each.

## Hint 3: Backfill and model switch
Five days are `432,000` seconds. Divide the images by that to get the speed you need, then divide by the speed of one GPU and round up. For the last question: can a query vector from the new model be compared with an image vector from the old one?
