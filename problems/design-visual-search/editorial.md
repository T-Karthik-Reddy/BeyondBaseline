# Editorial: Visual Search over 500 Million Images

- **Full vectors:** `500,000,000 × 512 × 4 = 1,024 GB`. Too large and expensive to keep in memory.
- **Codes in memory:** `500,000,000 × (64 + 8) = 36 GB`. This fits on one machine.
- **Codes scanned per query:** `500,000,000 × 64 / 65,536 = 488,281`, about 0.1% of the data.
- **Time left for the scan:** `150 − (10 + 30 + 25 + 15) = 70 ms`.
- **SSD reads at the peak:** `1,000 × 200 × 2,048 = 409.6 MB/s`.
- **GPUs for the backfill:** `500,000,000 / 432,000 = 1,157` images per second, and `1,157 / 400 = 2.9`, so **3**.

> **Key insight:** two steps give both speed and quality. Compressed codes find good candidates cheaply, and the full vectors put a short list in the right order. The codes alone lose accuracy, and the full vectors alone do not fit in memory.

## Switching the model
Two embedding models place images in unrelated spaces, even with the same number of dimensions. Comparing a new query with old image vectors gives meaningless results **without any error**. So the new index has to be complete before it answers queries. Build it next to the old one, compare quality on a sample of real queries, then move all traffic at once and keep the old index for a quick way back.

## What to measure
- Recall of the compressed search against an exact search on a sample. More clusters per query raise recall and latency.
- New products during the backfill: they must be written to **both** indexes, or they are missing after the switch.
