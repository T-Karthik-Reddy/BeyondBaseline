import math


def bm25_scores(docs, query, k1=1.5, b=0.75):
    n = len(docs)
    if not n:
        return []
    avg_len = sum(map(len, docs)) / float(n)
    vocab_df = {}
    for d in docs:
        for tok in set(d):
            vocab_df[tok] = vocab_df.get(tok, 0) + 1

    out = []
    for d in docs:
        dl = len(d)
        if dl == 0 or avg_len == 0:
            out.append(0.0)
            continue
        total = 0.0
        for q in query:
            tf = d.count(q)
            if tf > 0:
                df = vocab_df.get(q, 0)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                num = tf * (k1 + 1.0)
                den = tf + k1 * (1.0 - b + b * dl / avg_len)
                total += idf * (num / den)
        out.append(total)
    return out


def reciprocal_rank_fusion(rankings, k=60):
    agg = {}
    for lst in rankings:
        for i in range(len(lst)):
            doc = lst[i]
            agg[doc] = agg.get(doc, 0.0) + 1.0 / float(k + i + 1)
    return [doc for doc, _ in sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))]
