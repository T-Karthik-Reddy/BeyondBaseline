import numpy as np


def grade(payload: dict, seed: int = 602) -> dict:
    def ref(rels, k):
        r = np.asarray(rels, dtype=np.float64)[:k]
        d = np.log2(np.arange(2, r.size + 2))
        dcg = float(np.sum((2.0 ** r - 1.0) / d))
        idcg = float(np.sum((2.0 ** np.sort(rels)[::-1][:k] - 1.0) / d))
        return 0.0 if idcg == 0 else dcg / idcg
    rp, rz = ref([0, 3, 1, 2], 3), 0.0
    checks = [
        {"id": "perf", "name": "Perfect ordering gives NDCG=1.0", "passed": abs(float(payload["perfect"]) - 1.0) < 1e-6, "message": f"val={payload['perfect']:.4f}"},
        {"id": "part", "name": "Partial ordering matches exact NDCG@3", "passed": abs(float(payload["partial"]) - rp) < 1e-6, "message": f"val={payload['partial']:.5f}, ref={rp:.5f}"},
        {"id": "zero", "name": "All-zero relevance returns 0.0 safely", "passed": abs(float(payload["zero"]) - rz) < 1e-9, "message": f"val={payload['zero']}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"ndcg3": float(payload["partial"])}}
