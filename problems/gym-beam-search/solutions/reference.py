import math


def beam_search(step_fn, bos, eos, beam_size, max_len, alpha=0.0):
    # Entries are (-total, tokens), so sorting gives the best total and then the smaller token list.
    live, finished = [(0.0, [])], []
    for _ in range(max_len):
        pool = []
        for cost, tokens in live:
            for token, log_prob in enumerate(step_fn([bos] + tokens)):
                if log_prob > -math.inf:
                    pool.append((cost - float(log_prob), tokens + [token]))
        kept = sorted(pool)[:beam_size]
        finished += [entry for entry in kept if entry[1][-1] == eos]
        live = [entry for entry in kept if entry[1][-1] != eos]
        if not live:
            break
    cost, tokens = min((cost / len(tokens) ** alpha, tokens) for cost, tokens in finished + live)
    return tokens, -cost
