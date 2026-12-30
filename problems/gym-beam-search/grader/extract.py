import json
import numpy as np
import solution

BOS, EOS, VOCAB = 0, 1, 5


def _model(seed, index, eos_bias=0.0):
    """A small random language model: the next token depends on the last token and the position."""
    logits = np.random.default_rng([seed, index]).normal(scale=1.5, size=(8, VOCAB, VOCAB))
    logits[:, :, EOS] += eos_bias
    logits[:, :, BOS] = -np.inf
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))

    def step(tokens):
        return log_probs[len(tokens) - 1, tokens[-1]].tolist()

    return step


def _run(step, beam_size, max_len, alpha=0.0):
    tokens, score = solution.beam_search(step, BOS, EOS, beam_size, max_len, alpha)
    return [[int(t) for t in tokens], float(score)]


def run_extract(seed: int = 855):
    after_eos = []

    def watched(tokens, step=_model(seed, 0, eos_bias=1.0)):
        if EOS in tokens:
            after_eos.append(list(tokens))
        return step(tokens)

    flat = [-np.inf, float(np.log(0.2)), float(np.log(0.4)), float(np.log(0.4)), -np.inf]
    return {
        "greedy": [_run(_model(seed, i), 1, 6) for i in range(6)],
        "beam": [_run(_model(seed, i), 3, 6) for i in range(12)],
        "wide": [_run(_model(seed, i), 2000, 4) for i in range(4)],
        "penalty": [_run(_model(seed, i, eos_bias=1.0), 4, 7, alpha=a) for i in range(6) for a in (0.0, 0.7, 1.0)],
        "unfinished": [_run(_model(seed, i, eos_bias=-50.0), 3, 5) for i in range(3)],
        "tie": _run(lambda tokens: flat, 2, 3),
        "watched": _run(watched, 4, 7),
        "steps_after_eos": len(after_eos),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
