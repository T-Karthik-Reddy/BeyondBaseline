## Hint 1 — Conceptual
Dot product `q @ d` equals cosine similarity **only** when both `q` and `d` have unit L2 norm. Otherwise a long document with norm `10.0` crushes an exact match with norm `1.0`.

## Hint 2 — Diagnostic
Print a chunk returned by `chunk_document(...)` — notice its `"metadata"` dict is empty `{}`! Check `QueryCache.put()` — it never evicts when `len(self._store) > self.max_size`.

## Hint 3 — Implementation
Use `collections.OrderedDict` in `cache.py` (`move_to_end` + `popitem(last=False)`) for a 10-line O(1) LRU cache. Guard zero vectors with `max(norm, 1e-12)` during L2 normalization.
