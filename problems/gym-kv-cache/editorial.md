# Editorial: Why KV-Caching Turns O(T³) into O(T²)

Recomputing full self-attention for every generated token wastes work on keys and values of past tokens that never change under causal masking. Caching `(K, V)` reduces per-token decoding attention cost from `O(t² · D)` to `O(t · D)` while remaining **mathematically identical** to full sequence attention.
