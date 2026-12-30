# Low-Latency Retrieval

**AI policy: allowed.** The starter is exact search. It is always right, and it is both too large and too slow.

You get 4,000 document vectors with 64 dimensions, scaled to length 1. For each query, return the 10 documents with the highest cosine similarity.

## Interface
Write two functions in `retrieval.py`:

```python
def build_index(docs: np.ndarray) -> object: ...
def search(index, queries: np.ndarray, k: int) -> np.ndarray: ...   # shape (n_queries, k)
```

The grader pickles the result of `build_index`, measures its size, and gives `search` only the unpickled copy. Building time is not scored.

## Targets

| Metric | Starter | Pass | Gold |
|---|---:|---:|---:|
| **Recall@10** | 1.00 | `>= 0.90` | `>= 0.94` |
| **Index size** | 2,000 KB | `<= 300 KB` | `<= 80 KB` |
| **Search time** (vs reference) | very slow | `<= 6x` | `<= 2x` |

Recall@10 is the share of the true top 10 that you return.
