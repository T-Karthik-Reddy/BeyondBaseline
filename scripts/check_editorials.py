#!/usr/bin/env python3
"""Check editorial depth across BeyondBaseline problems.

Enforces >= 300 words on the PR #9 deep-content problems, and reports honest
word-count stats across the entire problem library.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"

STRICT_PREFIXES = (
    "sim-train-eval-mode",
    "sim-kv-cache-leak",
    "sim-moe-router-collapse",
    "sim-int8-quantization",
    "sim-embedding-skew",
    "sim-pit-join-leakage",
    "sim-rng-state-drift",
    "sim-tokenizer-skew",
    "sim-calibration-drift",
    "sim-threshold-drift",
    "sim-chunk-boundary-rag",
    "sim-agent-memory-poison",
    "sim-batch-padding-mask",
    "sim-label-encoding-drift",
    "sim-dynamic-batching",
    "gym-expert-lora-forward",
    "gym-expert-speculative-decode",
    "gym-expert-moe-routing",
    "gym-expert-ivf-pq",
    "gym-expert-qr-svd",
    "gym-iou-matrix",
    "gym-tf-idf",
    "gym-gradient-clipping",
    "gym-ndcg-ranking",
    "gym-rrf-fusion",
    "gym-gaussian-nb",
    "gym-agent-retry-backoff",
    "gym-expected-calibration-error",
    "gym-tool-schema-validator",
    "gym-kl-divergence",
    "gym-psi-drift",
    "gym-cosine-retrieval",
    "gym-knn-classifier",
    "gym-ridge-regression",
)

def main() -> int:
    failures: list[str] = []
    counts: list[tuple[str, int]] = []
    for pdir in sorted(PROBLEMS.iterdir()):
        if not pdir.is_dir() or not (pdir / "problem.yaml").exists():
            continue
        ed = pdir / "editorial.md"
        words = len(ed.read_text(encoding="utf-8").split()) if ed.exists() else 0
        counts.append((pdir.name, words))
        if pdir.name in STRICT_PREFIXES and words < 300:
            failures.append(f"{pdir.name}: editorial.md has only {words} words (minimum 300)")

    print(f"Checked {len(counts)} problems; avg editorial length = {sum(w for _, w in counts) / max(1, len(counts)):.0f} words")
    strict_rows = [(s, w) for s, w in counts if s in STRICT_PREFIXES]
    if strict_rows:
        print(f"PR #9 strict set ({len(strict_rows)} problems): min={min(w for _, w in strict_rows)} words, avg={sum(w for _, w in strict_rows)/len(strict_rows):.0f} words")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("OK: all PR #9 editorials meet >= 300 word floor.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
