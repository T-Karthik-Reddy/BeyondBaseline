#!/usr/bin/env python3
"""Verify representative Gym and Arena reference solutions across multiple seeds."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"
SEEDS = [11, 29, 42, 101, 2027]

# (slug, module_alias, is_arena)
TARGETS = [
    ("gym-ridge-regression", "solution", False),
    ("gym-logistic-regression", "solution", False),
    ("gym-kmeans", "solution", False),
    ("gym-stable-softmax", "solution", False),
    ("gym-linear-regression", "solution", False),
    ("arena-compact-classifier", "model", True),
    ("arena-fast-retrieval", "retrieval", True),
    ("arena-small-image-classifier", "classifier", True),
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    failures: list[str] = []
    seed_outputs: dict[str, list[dict]] = {}

    for slug, alias, is_arena in TARGETS:
        pdir = PROBLEMS / slug
        ref_path = pdir / "solutions" / "reference.py"
        extract_path = pdir / "grader" / "extract.py"
        grade_path = pdir / "grader" / "grade.py"

        grade_mod = _load_module(f"grade_{slug}", grade_path)
        prev = sys.modules.get(alias)
        try:
            ref_mod = _load_module(f"ref_{slug}", ref_path)
            sys.modules[alias] = ref_mod
            extract_mod = _load_module(f"extract_{slug}", extract_path)

            outputs_for_slug: list[dict] = []
            for seed in SEEDS:
                payload = extract_mod.run_extract(seed=seed)
                outputs_for_slug.append(payload)
                if is_arena:
                    ref_ms = max(1.0, float(payload.get("elapsed_ms", 1.0)))
                    res = grade_mod.grade(payload, seed=seed, ref_elapsed_ms=ref_ms)
                else:
                    res = grade_mod.grade(payload, seed=seed)

                if not res.get("passed", False):
                    failures.append(f"{slug} [seed={seed}]: FAILED ({res.get('summary')})")
            seed_outputs[slug] = outputs_for_slug
        except Exception as exc:
            failures.append(f"{slug}: ERROR ({type(exc).__name__}: {exc})")
        finally:
            if prev is None:
                sys.modules.pop(alias, None)
            else:
                sys.modules[alias] = prev

        if not any(f.startswith(slug) for f in failures):
            print(f"  [OK] {slug}: passed all {len(SEEDS)} seeds {SEEDS}")

    # Confirm at least one seed-sensitive problem actually varies across seeds.
    varied_slugs: list[str] = []
    for slug, outputs in seed_outputs.items():
        if len(outputs) < 2:
            continue
        p0, p1 = outputs[0], outputs[1]
        # Ignore timing fields when checking sensitivity.
        norm0 = {k: v for k, v in p0.items() if k != "elapsed_ms"}
        norm1 = {k: v for k, v in p1.items() if k != "elapsed_ms"}
        if norm0 != norm1:
            varied_slugs.append(slug)

    if not varied_slugs:
        failures.append("No problem produced different outputs across distinct seeds.")
    else:
        print(f"  [OK] Seed sensitivity verified on: {', '.join(varied_slugs)}")

    if failures:
        print("\nMulti-seed verification FAILED:")
        for f in failures:
            print("  -", f)
        return 1

    print(f"\nAll {len(TARGETS)} problems passed multi-seed verification ({len(SEEDS)} seeds each).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
