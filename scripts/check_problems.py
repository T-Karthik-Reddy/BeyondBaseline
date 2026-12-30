#!/usr/bin/env python3
"""Automated quality gate for all BeyondBaseline problems.

Checks per PLAN.md:
1. Unmodified starter code MUST fail.
2. Every Flight Simulator mutant MUST fail patch grading.
3. Reference solution (and its diagnosis test) MUST pass & kill all mutants.
4. Alternative valid solution MUST pass.
5. Repeated runs with the same seed MUST yield identical deterministic results.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS_DIR = ROOT / "problems"


def _run_in_temp(files: dict[str, str], code: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for rel, content in files.items():
            target = tmp_path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        runner = tmp_path / "__runner__.py"
        runner.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(runner)],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return {"__error__": f"{proc.stderr.strip() or proc.stdout.strip()}"}
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {"__error__": "no output produced"}
        return json.loads(lines[-1])


def _read_dir(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for p in sorted(path.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts:
            out[p.relative_to(path).as_posix()] = p.read_text(encoding="utf-8")
    return out


def _grade(grade_code: str, payload: dict, seed: int, ref_ms: float | None = None) -> dict:
    ns: dict = {}
    exec(compile(grade_code, "grade.py", "exec"), ns)
    fn = ns["grade"]
    import inspect

    sig = inspect.signature(fn)
    if "ref_elapsed_ms" in sig.parameters:
        return fn(payload, seed=seed, ref_elapsed_ms=ref_ms)
    return fn(payload, seed=seed)


def _extract_runner_code(extract_code: str, seed: int) -> str:
    return (
        "import json, sys\n"
        "sys.path.insert(0, '.')\n"
        f"{extract_code}\n"
        f"print(json.dumps(run_extract(seed={seed})))\n"
    ).replace('if __name__ == "__main__":\n    print(json.dumps(run_extract()))', "")


def _diagnosis_runner_code(diag_file: str, slug: str) -> str:
    mod_name = Path(diag_file).stem
    return (
        "import json, sys\n"
        "sys.path.insert(0, '.')\n"
        f"import {mod_name} as _diag_mod\n"
        "try:\n"
        "    if hasattr(_diag_mod, 'run_diagnosis'):\n"
        "        _diag_mod.run_diagnosis()\n"
        f"    elif {slug!r} == 'sim-target-leakage':\n"
        "        import data_gen, features, splitter, pipeline\n"
        "        _diag_mod.check_pipeline(data_gen.build_dataset, splitter.split_train_test, pipeline.fit_and_evaluate, features.FEATURE_COLS)\n"
        f"    elif {slug!r} == 'sim-rag-retrieval':\n"
        "        from chunker import chunk_document\n"
        "        from retriever import Retriever\n"
        "        from cache import QueryCache\n"
        "        _diag_mod.check_rag(chunk_document, Retriever, QueryCache)\n"
        "    else:\n"
        f"        raise ValueError('Unknown diagnosis harness for {diag_file} in {slug}')\n"
        "    print(json.dumps({'ok': True}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'ok': False, 'error': str(exc)}))\n"
    )


def check_problem(pdir: Path) -> list[str]:
    errors: list[str] = []
    meta = yaml.safe_load((pdir / "problem.yaml").read_text(encoding="utf-8"))
    slug = meta["slug"]
    track = meta["track"]
    seed = int(meta.get("seed", 42))

    # System design validation
    if track == "design":
        spec_path = pdir / "grader" / "spec.json"
        if not spec_path.exists():
            return [f"{slug}: missing grader/spec.json"]
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if not spec.get("fields") or not spec.get("tradeoff_question"):
            errors.append(f"{slug}: design spec incomplete")
        else:
            print(f"[PASS] {slug} (design) — {len(spec['fields'])} quantitative fields + tradeoff")
        return errors

    workspace = _read_dir(pdir / "workspace")
    extract_code = (pdir / "grader" / "extract.py").read_text(encoding="utf-8")
    grade_code = (pdir / "grader" / "grade.py").read_text(encoding="utf-8")
    entry_file = meta.get("entry_file", "solution.py")

    extract_script = _extract_runner_code(extract_code, seed)

    # Load reference solution
    ref_single = pdir / "solutions" / "reference.py"
    if ref_single.exists():
        ref_files = {**workspace, entry_file: ref_single.read_text(encoding="utf-8")}
    else:
        ref_files = {**workspace, **_read_dir(pdir / "solutions" / "reference")}

    # Load alternative solution
    alt_single = pdir / "solutions" / "alternative.py"
    if alt_single.exists():
        alt_files = {**workspace, entry_file: alt_single.read_text(encoding="utf-8")}
    else:
        alt_files = {**ref_files, **_read_dir(pdir / "solutions" / "alternative")}

    # 1. Reference solution must pass + determinism check
    ref_p1 = _run_in_temp(ref_files, extract_script)
    ref_p2 = _run_in_temp(ref_files, extract_script)
    if "__error__" in ref_p1:
        return [f"{slug}: reference errored: {ref_p1['__error__']}"]
    ref_ms = ref_p1.get("elapsed_ms")
    ref_g1 = _grade(grade_code, ref_p1, seed, ref_ms=ref_ms)
    ref_g2 = _grade(grade_code, ref_p2, seed, ref_ms=ref_ms)
    if not ref_g1["passed"]:
        errors.append(f"{slug}: reference FAILED: {ref_g1['summary']} -> {ref_g1['checks']}")
    # Compare determinism ignoring elapsed_ms jitter
    p1_det = {k: v for k, v in ref_p1.items() if k != "elapsed_ms"}
    p2_det = {k: v for k, v in ref_p2.items() if k != "elapsed_ms"}
    if json.dumps(p1_det, sort_keys=True) != json.dumps(p2_det, sort_keys=True):
        errors.append(f"{slug}: reference is NOT deterministic across repeated runs with seed={seed}")
    if ref_g1["passed"] != ref_g2["passed"]:
        errors.append(f"{slug}: reference grading differed across repeated runs")

    # 2. Alternative valid solution must pass
    alt_p = _run_in_temp(alt_files, extract_script)
    if "__error__" in alt_p:
        errors.append(f"{slug}: alternative errored: {alt_p['__error__']}")
    else:
        alt_g = _grade(grade_code, alt_p, seed, ref_ms=ref_ms)
        if not alt_g["passed"]:
            errors.append(f"{slug}: alternative FAILED: {alt_g['summary']} -> {alt_g['checks']}")

    # 3. Unmodified starter code must FAIL
    start_p = _run_in_temp(workspace, extract_script)
    if "__error__" not in start_p:
        start_g = _grade(grade_code, start_p, seed, ref_ms=ref_ms)
        if start_g["passed"]:
            errors.append(f"{slug}: UNMODIFIED starter code unexpectedly PASSED!")

    # 4. Flight simulator mutants must fail patch grading & be killed by reference diagnosis test
    mutants_dir = pdir / "mutants"
    if track == "simulator" and mutants_dir.exists():
        diag_script = _diagnosis_runner_code(meta["diagnosis_file"], slug)
        # Reference diagnosis test must pass on reference codebase
        ref_diag = _run_in_temp(ref_files, diag_script)
        if not ref_diag.get("ok"):
            errors.append(f"{slug}: reference diagnosis test FAILED on clean reference: {ref_diag}")

        # Starter diagnosis test must pass on clean reference (valid naive smoke check, not broken stub)
        starter_ref_diag = _run_in_temp(
            {**ref_files, meta["diagnosis_file"]: workspace[meta["diagnosis_file"]]},
            diag_script,
        )
        if not starter_ref_diag.get("ok"):
            errors.append(f"{slug}: starter diagnosis test FAILED on clean reference: {starter_ref_diag}")

        # Starter diagnosis test must NOT kill all mutants
        starter_kills = 0
        mutants = sorted(d for d in mutants_dir.iterdir() if d.is_dir())
        if not mutants:
            errors.append(f"{slug}: simulator has no mutants")
        for mdir in mutants:
            m_files = {**ref_files, **_read_dir(mdir)}
            # Mutant must fail patch grader
            mp = _run_in_temp(m_files, extract_script)
            if "__error__" not in mp:
                mg = _grade(grade_code, mp, seed, ref_ms=ref_ms)
                if mg["passed"]:
                    errors.append(f"{slug}: mutant '{mdir.name}' unexpectedly PASSED patch grader!")
            # Reference diagnosis test must KILL mutant
            kill_res = _run_in_temp(m_files, diag_script)
            if kill_res.get("ok"):
                errors.append(f"{slug}: reference diagnosis test FAILED to kill mutant '{mdir.name}'!")
            # Check starter diagnosis
            s_files = {**m_files, meta["diagnosis_file"]: workspace[meta["diagnosis_file"]]}
            s_kill = _run_in_temp(s_files, diag_script)
            if not s_kill.get("ok"):
                starter_kills += 1
        if starter_kills == len(mutants):
            errors.append(f"{slug}: starter diagnosis test unexpectedly killed all {len(mutants)} mutants!")

    status = "PASS" if not errors else "FAIL"
    print(f"[{status}] {slug} ({track}) — ref: {ref_g1['summary']}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slugs", nargs="*", help="check only these problems")
    parser.add_argument("--shard", default="1/1", help="check part of the library, for example 2/4")
    args = parser.parse_args()

    all_errors: list[str] = []
    dirs = sorted(p for p in PROBLEMS_DIR.iterdir() if p.is_dir() and (p / "problem.yaml").exists())
    unknown = set(args.slugs) - {d.name for d in dirs}
    if unknown:
        parser.error(f"no such problem: {', '.join(sorted(unknown))}")
    if args.slugs:
        dirs = [d for d in dirs if d.name in args.slugs]
    part, parts = (int(n) for n in args.shard.split("/"))
    if not 1 <= part <= parts:
        parser.error("--shard must look like 2/4")
    dirs = dirs[part - 1 :: parts]
    for pdir in dirs:
        all_errors.extend(check_problem(pdir))
    if all_errors:
        print("\nPROBLEM CHECK FAILURES:")
        for e in all_errors:
            print("  -", e)
        return 1
    print(f"\nAll {len(dirs)} problems passed automated checks!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
