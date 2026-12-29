def _replace_once(seq, pair, replacement):
    res = []
    i = 0
    while i < len(seq):
        if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
            res.append(replacement)
            i += 2
        else:
            res.append(seq[i])
            i += 1
    return res


def train_bpe(ids, num_merges):
    tokens = list(ids)
    merges = []
    next_id = 256
    for _ in range(num_merges):
        if len(tokens) < 2:
            break
        freq = {}
        for i in range(len(tokens) - 1):
            p = (tokens[i], tokens[i + 1])
            freq[p] = freq.get(p, 0) + 1
        top_pair = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        tokens = _replace_once(tokens, top_pair, next_id)
        merges.append((top_pair, next_id))
        next_id += 1
    return merges


def encode(text, merges):
    tokens = list(text.encode("utf-8"))
    for pair, nid in merges:
        tokens = _replace_once(tokens, pair, nid)
    return tokens


def decode(ids, merges):
    table = {i: [i] for i in range(256)}
    for (a, b), nid in merges:
        table[nid] = table[a] + table[b]
    byte_vals = []
    for tid in ids:
        byte_vals.extend(table[tid])
    return bytes(byte_vals).decode("utf-8", errors="replace")
