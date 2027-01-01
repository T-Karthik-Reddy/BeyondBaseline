# TF-IDF Matrix with Smooth IDF

Implement `compute_tfidf(docs)` where `docs` is a list of lowercase token lists.
- Build sorted vocabulary `vocab`.
- `tf(d, t) = count(t in d)`.
- `idf(t) = log((1 + N) / (1 + df(t))) + 1`.
- L2-normalize each document row (leave all-zero rows as zero). Return `(matrix, vocab)`.
