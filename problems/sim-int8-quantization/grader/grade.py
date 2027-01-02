def grade(payload: dict, seed: int = 904) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    scale_err = float(payload.get("scale_err", 1.0))
    add(
        "uint8-scale",
        "Unsigned uint8 calibration divides range by 255",
        scale_err < 1e-6,
        f"|scale - expected|={scale_err:.2e}",
    )

    add(
        "clip-overflow",
        "Quantization clips before integer cast to prevent wrap-around",
        payload.get("int8_clipped") and payload.get("uint8_clipped"),
        f"q_int8={payload.get('q_int8')}, q_uint8={payload.get('q_uint8')}",
    )

    zp_err = float(payload.get("zp_err", 1.0))
    rt_err = float(payload.get("rt_max_err", 1.0))
    add(
        "zero-point-dequant",
        "Asymmetric dequantization subtracts zero_point accurately",
        zp_err < 1e-6 and rt_err < 0.05,
        f"zp_err={zp_err:.2e}, roundtrip_max_err={rt_err:.4f}",
    )

    spike_scale_err = float(payload.get("spike_scale_err", 1.0))
    spike_rt_err = float(payload.get("spike_rt_err", 999.0))
    shift_ok = (
        bool(payload.get("spike_i8_sat"))
        and bool(payload.get("spike_u8_sat"))
        and bool(payload.get("spike_finite"))
        and bool(payload.get("spike_signs_ok"))
        and spike_scale_err < 1e-6
        and spike_rt_err <= 0.35
    )
    add(
        "constraint-shift-outlier-spike",
        "[Constraint Shift] Heavy-tailed outlier spike saturates cleanly with bounded error",
        shift_ok,
        f"i8_sat={payload.get('spike_i8_sat')}, u8_sat={payload.get('spike_u8_sat')}, scale_err={spike_scale_err:.2e}, rt_err={spike_rt_err:.4f}",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "roundtrip_max_err": rt_err,
            "scale_err": scale_err,
            "spike_rt_err": round(spike_rt_err, 4),
        },
    }
