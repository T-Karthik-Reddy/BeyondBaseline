#!/usr/bin/env python3
"""Verify every Python Drill's starterCode fails its testCode and solutionCode passes."""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path("src/stage6/PythonDrills.tsx")


def extract_field(block: str, field: str) -> str:
    m = re.search(rf"{field}:\s*`([\s\S]*?)`,\s*(?:\n|$)", block)
    if not m:
        raise ValueError(f"Could not extract {field}")
    return m.group(1)


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    # Split on drill entries: `{ id: '...'`
    parts = re.split(r"\n\s*\{\s*\n\s*id:\s*'", text)
    if len(parts) < 2:
        print("FAIL: Could not find drills in", SRC)
        return 1

    drills = parts[1:]
    failures: list[str] = []
    for raw in drills:
        drill_id = raw.split("'", 1)[0]
        try:
            starter = extract_field(raw, "starterCode")
            solution = extract_field(raw, "solutionCode")
            test = extract_field(raw, "testCode")
        except ValueError as exc:
            failures.append(f"{drill_id}: parse error ({exc})")
            continue

        # Solution MUST pass
        try:
            ns_sol: dict = {"__name__": "__main__"}
            exec(compile(solution + "\n" + test, f"{drill_id}_solution.py", "exec"), ns_sol)
        except Exception as exc:
            failures.append(f"{drill_id}: solution FAILED ({type(exc).__name__}: {exc})")
            continue

        # Starter MUST fail
        starter_passed = False
        try:
            ns_start: dict = {"__name__": "__main__"}
            exec(compile(starter + "\n" + test, f"{drill_id}_starter.py", "exec"), ns_start)
            starter_passed = True
        except Exception:
            pass

        if starter_passed:
            failures.append(f"{drill_id}: starter unexpectedly PASSED testCode")
        else:
            print(f"  [OK] {drill_id}: starter fails, solution passes")

    if failures:
        print("\nDrill quality gate FAILED:")
        for f in failures:
            print("  -", f)
        return 1

    print(f"\nAll {len(drills)} Python drills passed starter-fails / solution-passes gate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
