import itertools
import numpy as np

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


def _beam(step, beam_size, max_len, alpha=0.0):
    live, done = [([], 0.0)], []
    for _ in range(max_len):
        pool = [(tokens + [t], total + lp) for tokens, total in live
                for t, lp in enumerate(step([BOS] + tokens)) if lp > -np.inf]
        kept = sorted(pool, key=lambda c: (-c[1], c[0]))[:beam_size]
        done += [c for c in kept if c[0][-1] == EOS]
        live = [c for c in kept if c[0][-1] != EOS]
        if not live:
            break
    ranked = [(tokens, total / len(tokens) ** alpha) for tokens, total in done + live]
    return min(ranked, key=lambda c: (-c[1], c[0]))


def _best_of_all(step, max_len):
    best = ([], -np.inf)
    for n in range(1, max_len + 1):
        for body in itertools.product([2, 3, 4], repeat=n - 1):
            for last in ([EOS, 2, 3, 4] if n == max_len else [EOS]):
                tokens = [*body, last]
                total = sum(step([BOS] + tokens[:i])[t] for i, t in enumerate(tokens))
                if total > best[1]:
                    best = (tokens, total)
    return best


def _same(got, want):
    try:
        return list(got[0]) == want[0] and abs(float(got[1]) - want[1]) < 1e-8
    except (TypeError, ValueError, IndexError):
        return False


def grade(payload: dict, seed: int = 855) -> dict:
    checks = []

    def compare(cid, name, case, wanted):
        got = payload.get(case) or []
        right = sum(_same(g, w) for g, w in zip(got, wanted))
        checks.append({"id": cid, "name": name, "passed": right == len(wanted) == len(got),
                       "message": f"{right} of {len(wanted)} sequences match"})

    compare("greedy", "A beam of 1 is greedy decoding", "greedy", [_beam(_model(seed, i), 1, 6) for i in range(6)])
    compare("beam", "A beam of 3 keeps the best sequences", "beam", [_beam(_model(seed, i), 3, 6) for i in range(12)])
    compare("wide", "A very wide beam finds the best sequence of all", "wide", [_best_of_all(_model(seed, i), 4) for i in range(4)])
    compare("penalty", "The length penalty chooses the winner", "penalty",
            [_beam(_model(seed, i, eos_bias=1.0), 4, 7, a) for i in range(6) for a in (0.0, 0.7, 1.0)])
    compare("unfinished", "Unfinished sequences count at max_len", "unfinished",
            [_beam(_model(seed, i, eos_bias=-50.0), 3, 5) for i in range(3)])
    tie, extra = payload.get("tie"), payload.get("steps_after_eos")
    checks.append({"id": "tie", "name": "Equal totals use the smaller token list",
                   "passed": _same(tie, ([2, 2, 2], 3 * float(np.log(0.4)))),
                   "message": f"got {tie}"})
    checks.append({"id": "eos", "name": "Finished sequences are never extended",
                   "passed": extra == 0 and _same(payload.get("watched"), _beam(_model(seed, 0, eos_bias=1.0), 4, 7)),
                   "message": f"step_fn saw a finished sequence {extra} times"})

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
