import heapq
import numpy as np


def beam_search(step_fn, bos, eos, beam_size, max_len, alpha=0.0):
    beams = [((), 0.0)]
    results = []

    def rank(item):
        return -item[1], item[0]

    for length in range(1, max_len + 1):
        options = []
        for tokens, total in beams:
            log_probs = np.asarray(step_fn([bos, *tokens]), dtype=float)
            options += [((*tokens, int(t)), total + log_probs[t]) for t in np.flatnonzero(np.isfinite(log_probs))]
        beams = []
        for tokens, total in heapq.nsmallest(beam_size, options, key=rank):
            if tokens[-1] == eos or length == max_len:
                results.append((tokens, total / length ** alpha))
            else:
                beams.append((tokens, total))
        if not beams:
            break
    tokens, score = min(results, key=rank)
    return list(tokens), float(score)
