# Visual Search over 500 Million Images

A marketplace wants "search by photo". Each product image becomes a vector, and a query returns the closest ones.

## Data

- `500,000,000` images. Each vector has `512` dimensions at `4` bytes each.
- For fast search, every vector is also stored as a compressed code of `64` bytes plus an `8`-byte id. These stay **in memory**. The full vectors stay on **SSD**.

## Search

- The vectors are split into `65,536` clusters of about equal size. Each query scans the codes in the `64` closest clusters.
- The best `200` candidates are then re-ranked with their full vectors, read from SSD.
- Peak traffic is `1,000` queries per second.

## Latency limit: `150 ms` at p99

- Network: `10 ms`
- Turning the photo into a vector: `30 ms`
- Re-ranking, including the SSD reads: `25 ms`
- Stock and safety filters: `15 ms`
- **Question:** how much is left for scanning the clusters?

## New model

A new embedding model is ready. All images must be embedded again within `5` days. One GPU handles `400` images per second.

Use decimal units (`1 GB = 10⁹ bytes`, `1 MB = 10⁶ bytes`). Round the number of GPUs up. Fill in the six fields, then choose how to switch to the new model.
