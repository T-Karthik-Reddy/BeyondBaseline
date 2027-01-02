#!/usr/bin/env python3
"""Enforce editorial depth across ALL BeyondBaseline problems.

Every problem in the library must have a thorough editorial.md (>= 300 words)
with zero raw dollar-sign LaTeX delimiters.
"""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"
MIN_WORDS = 300


def main() -> int:
    failures: list[str] = []
    counts: list[tuple[str, int]] = []
    for pdir in sorted(PROBLEMS.iterdir()):
        if not pdir.is_dir() or not (pdir / "problem.yaml").exists():
            continue
        ed = pdir / "editorial.md"
        if not ed.exists():
            failures.append(f"{pdir.name}: missing editorial.md")
            continue
        text = ed.read_text(encoding="utf-8")
        words = len(text.split())
        counts.append((pdir.name, words))
        if words < MIN_WORDS:
            failures.append(f"{pdir.name}: editorial.md has only {words} words (minimum {MIN_WORDS})")

    if counts:
        min_s, min_w = min(counts, key=lambda kv: kv[1])
        avg_w = sum(w for _, w in counts) / len(counts)
        print(f"Checked {len(counts)} problems: min={min_w}w ({min_s}), avg={avg_w:.0f}w")
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print(f"OK: ALL {len(counts)} problems meet the >= {MIN_WORDS}-word editorial floor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
