# Editorial: Three Classic RAG Production Failures

1. **Unnormalized dot-product search**: Switching from cosine similarity to inner product without L2-normalizing embeddings biases retrieval toward high-norm vectors (often noisy/long boilerplate chunks).
2. **Dropped metadata during chunking**: If your text splitter returns bare strings or empty metadata dicts, downstream RBAC, tenant, or version filters silently break or fall back to unfiltered recall.
3. **Unbounded in-memory caches**: Caching raw query embeddings or responses inside a plain `dict` turns normal traffic diversity into a slow OOM crash. Use `OrderedDict` LRU eviction with an explicit cap.
