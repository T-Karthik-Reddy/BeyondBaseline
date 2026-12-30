def beam_search(step_fn, bos, eos, beam_size, max_len, alpha=0.0):
    """Return (tokens, score) for the best sequence. This version is only greedy decoding."""
    # TODO: keep beam_size sequences, set finished ones aside, and apply the length penalty
    tokens, total = [], 0.0
    while len(tokens) < max_len and (not tokens or tokens[-1] != eos):
        log_probs = step_fn([bos] + tokens)
        best = max(range(len(log_probs)), key=lambda t: log_probs[t])
        tokens.append(best)
        total += float(log_probs[best])
    return tokens, total
