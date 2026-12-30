# Editorial: Low-Latency Retrieval

**Fewer bytes per number.** Storing `int8` instead of `float64` makes the index 8 times smaller, about 266 KB here, and recall stays near 0.97. That already passes.

**Fewer numbers per document.** The vectors have 64 dimensions, but most of the signal lies in about 14 directions. Recall@10 on this dataset:

| Dimensions kept (`int8`) | Recall@10 | Index size |
|---:|---:|---:|
| 8 | 0.43 | 33 KB |
| 12 | 0.79 | 50 KB |
| 14 | 0.97 | 58 KB |
| 24 | 0.97 | 100 KB |
| 64 | 0.97 | 266 KB |

Recall collapses once you cut into the real signal and does not improve once you keep more than that. Finding this bend is the whole task.

**Speed** comes from one matrix product for all queries instead of a Python loop.

Real embedding models do not have such a clean cutoff, so measure this curve on your own data before you pick a size.
