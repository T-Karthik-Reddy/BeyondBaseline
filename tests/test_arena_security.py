#!/usr/bin/env python3
"""Security and integrity tests for Arena graders and Pareto metadata."""
from __future__ import annotations

import importlib.util
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ROOT / "problems"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_by_id(result: dict, check_id: str) -> dict:
    for c in result.get("checks", []):
        if c.get("id") == check_id:
            return c
    raise AssertionError(f"Missing check {check_id!r} in {result}")


def _parse_pareto_ref(yaml_text: str, ref_id: str) -> dict[str, float]:
    m = re.search(rf"id:\s*{re.escape(ref_id)}\b[^\n}}]*", yaml_text)
    if not m:
        raise AssertionError(f"Could not find Pareto reference {ref_id!r} in problem.yaml")
    line = m.group(0)
    out: dict[str, float] = {}
    for key in ("x", "y"):
        km = re.search(rf"\b{key}:\s*([0-9.eE+-]+)", line)
        if not km:
            raise AssertionError(f"Missing {key!r} for reference {ref_id!r}: {line}")
        out[key] = float(km.group(1))
    return out


class ArenaSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cc_dir = PROBLEMS / "arena-compact-classifier"
        self.cc_grade = _load_module("cc_grade", self.cc_dir / "grader" / "grade.py")
        self.fr_grade = _load_module("fr_grade", PROBLEMS / "arena-fast-retrieval" / "grader" / "grade.py")
        self.si_grade = _load_module("si_grade", PROBLEMS / "arena-small-image-classifier" / "grader" / "grade.py")

        # Load extract.py with a stub `model` module so we can unit-test helpers directly.
        prev = sys.modules.get("model")
        stub = type(sys)("model")
        sys.modules["model"] = stub
        try:
            self.cc_extract = _load_module("cc_extract_stub", self.cc_dir / "grader" / "extract.py")
        finally:
            if prev is None:
                sys.modules.pop("model", None)
            else:
                sys.modules["model"] = prev

    def _valid_cc_preds(self, seed: int = 2026) -> list[int]:
        return self.cc_grade._hidden_y_test(seed).tolist()

    def test_cc_model_bytes_100_without_artifact_fails_size(self) -> None:
        payload = {"preds": self._valid_cc_preds(), "artifact": None, "model_bytes": 100, "elapsed_ms": 10.0}
        res = self.cc_grade.grade(payload, seed=2026, ref_elapsed_ms=50.0)
        size_check = _check_by_id(res, "size")
        self.assertFalse(size_check["passed"])
        self.assertFalse(res["passed"])
        self.assertEqual(res["metrics"]["model_size_kb"], 9999.0)

    def test_cc_model_bytes_1_without_artifact_fails_size(self) -> None:
        payload = {"preds": self._valid_cc_preds(), "artifact": None, "model_bytes": 1, "elapsed_ms": 10.0}
        res = self.cc_grade.grade(payload, seed=2026, ref_elapsed_ms=50.0)
        size_check = _check_by_id(res, "size")
        self.assertFalse(size_check["passed"])
        self.assertFalse(res["passed"])
        self.assertEqual(res["metrics"]["model_size_kb"], 9999.0)

    def test_cc_spoofed_model_bytes_ignores_self_report_for_large_artifact(self) -> None:
        large_artifact = {"weights": [float(i) for i in range(70000)]}
        measured_bytes = self.cc_grade._measure_artifact_bytes(large_artifact)
        expected_kb = round(measured_bytes / 1024.0, 2)
        self.assertGreater(expected_kb, 250.0)

        payload = {"preds": self._valid_cc_preds(), "artifact": large_artifact, "model_bytes": 100, "elapsed_ms": 10.0}
        res = self.cc_grade.grade(payload, seed=2026, ref_elapsed_ms=50.0)
        size_check = _check_by_id(res, "size")
        self.assertFalse(size_check["passed"])
        self.assertEqual(res["metrics"]["model_size_kb"], expected_kb)

    def test_cc_extract_rejects_non_plain_artifact(self) -> None:
        with self.assertRaises(ValueError):
            self.cc_extract._to_plain_artifact(object())

    def test_all_three_arenas_fail_latency_without_ref_elapsed_ms(self) -> None:
        cc_payload = {
            "preds": self._valid_cc_preds(),
            "artifact": {"weights": [0.1] * 32},
            "model_bytes": 200,
            "elapsed_ms": 10.0,
        }
        cc_res = self.cc_grade.grade(cc_payload, seed=2026, ref_elapsed_ms=None)
        self.assertFalse(_check_by_id(cc_res, "latency")["passed"])
        self.assertFalse(cc_res["passed"])

        fr_payload = {"found": [[0] * 10 for _ in range(120)], "index_bytes": 4096, "elapsed_ms": 10.0}
        fr_res = self.fr_grade.grade(fr_payload, seed=77, ref_elapsed_ms=None)
        self.assertFalse(_check_by_id(fr_res, "latency")["passed"])
        self.assertFalse(fr_res["passed"])

        si_payload = {"labels": [0] * 600, "model_bytes": 4096, "elapsed_ms": 10.0}
        si_res = self.si_grade.grade(si_payload, seed=91, ref_elapsed_ms=None)
        self.assertFalse(_check_by_id(si_res, "latency")["passed"])
        self.assertFalse(si_res["passed"])

    def test_fr_and_si_reject_tiny_or_nan_bytes(self) -> None:
        for bad_val in (0, 15, -100, float("nan"), math.inf, True):
            fr_res = self.fr_grade.grade(
                {"found": [[0] * 10 for _ in range(120)], "index_bytes": bad_val, "elapsed_ms": 5.0},
                seed=77,
                ref_elapsed_ms=5.0,
            )
            self.assertFalse(_check_by_id(fr_res, "size")["passed"], f"fr should reject index_bytes={bad_val!r}")

            si_res = self.si_grade.grade(
                {"labels": [0] * 600, "model_bytes": bad_val, "elapsed_ms": 5.0},
                seed=91,
                ref_elapsed_ms=5.0,
            )
            self.assertFalse(_check_by_id(si_res, "size")["passed"], f"si should reject model_bytes={bad_val!r}")

    def test_cc_pareto_yaml_matches_measured_f1(self) -> None:
        yaml_text = (self.cc_dir / "problem.yaml").read_text(encoding="utf-8")
        starter_ref = _parse_pareto_ref(yaml_text, "starter")
        reference_ref = _parse_pareto_ref(yaml_text, "reference")

        prev = sys.modules.get("model")
        try:
            starter_mod = _load_module("cc_starter_model", self.cc_dir / "workspace" / "model.py")
            sys.modules["model"] = starter_mod
            starter_extract = _load_module("cc_extract_starter", self.cc_dir / "grader" / "extract.py")
            starter_payload = starter_extract.run_extract(seed=2026)

            ref_mod = _load_module("cc_ref_model", self.cc_dir / "solutions" / "reference.py")
            sys.modules["model"] = ref_mod
            ref_extract = _load_module("cc_extract_ref", self.cc_dir / "grader" / "extract.py")
            ref_payload = ref_extract.run_extract(seed=2026)
        finally:
            if prev is None:
                sys.modules.pop("model", None)
            else:
                sys.modules["model"] = prev

        ref_ms = max(1.0, ref_payload["elapsed_ms"])
        starter_res = self.cc_grade.grade(starter_payload, seed=2026, ref_elapsed_ms=ref_ms)
        ref_res = self.cc_grade.grade(ref_payload, seed=2026, ref_elapsed_ms=ref_ms)

        self.assertAlmostEqual(starter_ref["y"], starter_res["metrics"]["f1"], delta=0.02)
        self.assertAlmostEqual(reference_ref["y"], ref_res["metrics"]["f1"], delta=0.02)

    def test_fr_and_si_pareto_yaml_match_measured_metrics(self) -> None:
        cases = [
            ("arena-fast-retrieval", "retrieval", 77, "recall_at_10", self.fr_grade),
            ("arena-small-image-classifier", "classifier", 91, "accuracy", self.si_grade),
        ]
        for slug, alias, seed, metric_key, grade_mod in cases:
            pdir = PROBLEMS / slug
            yaml_text = (pdir / "problem.yaml").read_text(encoding="utf-8")
            starter_ref = _parse_pareto_ref(yaml_text, "starter")
            reference_ref = _parse_pareto_ref(yaml_text, "reference")
            prev = sys.modules.get(alias)
            try:
                starter_mod = _load_module(f"{slug}_starter", pdir / "workspace" / f"{alias}.py")
                sys.modules[alias] = starter_mod
                st_ext = _load_module(f"{slug}_ext_s", pdir / "grader" / "extract.py")
                st_payload = st_ext.run_extract(seed=seed)

                ref_mod = _load_module(f"{slug}_ref", pdir / "solutions" / "reference.py")
                sys.modules[alias] = ref_mod
                rf_ext = _load_module(f"{slug}_ext_r", pdir / "grader" / "extract.py")
                rf_payload = rf_ext.run_extract(seed=seed)
            finally:
                if prev is None:
                    sys.modules.pop(alias, None)
                else:
                    sys.modules[alias] = prev

            ref_ms = max(1.0, float(rf_payload["elapsed_ms"]))
            st_res = grade_mod.grade(st_payload, seed=seed, ref_elapsed_ms=ref_ms)
            rf_res = grade_mod.grade(rf_payload, seed=seed, ref_elapsed_ms=ref_ms)
            self.assertAlmostEqual(starter_ref["y"], st_res["metrics"][metric_key], delta=0.03, msg=f"{slug} starter")
            self.assertAlmostEqual(reference_ref["y"], rf_res["metrics"][metric_key], delta=0.03, msg=f"{slug} reference")


if __name__ == "__main__":
    unittest.main(verbosity=2)
