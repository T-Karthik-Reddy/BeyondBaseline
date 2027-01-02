import json

import numpy as np

from calibration import compute_qparams
from dequantize import dequantize
from ops import roundtrip
from quantize import quantize_int8, quantize_uint8


def run_extract(seed: int = 904):
    rng = np.random.default_rng(seed)

    # 1. uint8 scale calibration over asymmetric range.
    low = -2.0 - (seed % 3) * 0.5
    high = 10.0 + (seed % 5)
    t = np.array([low, 0.0, high], dtype=np.float64)
    scale_u8, zp_u8 = compute_qparams(t, symmetric=False)
    expected_scale = (high - low) / 255.0
    scale_err = float(abs(scale_u8 - expected_scale))

    # 2. Clipping prevents int8 and uint8 wrap-around overflow.
    q_int8 = quantize_int8(np.array([-50.0, 0.0, 50.0, 1.27]), scale=0.01, zero_point=0)
    int8_clipped = bool(int(q_int8[0]) == -128 and int(q_int8[2]) == 127 and int(q_int8[3]) == 127)

    q_uint8 = quantize_uint8(np.array([-5.0, 0.0, 50.0]), scale=0.05, zero_point=20)
    uint8_clipped = bool(int(q_uint8[0]) == 0 and int(q_uint8[2]) == 255)

    # 3. Asymmetric zero_point subtraction in dequantize.
    dq = dequantize(np.array([40, 140, 240], dtype=np.uint8), scale=0.05, zero_point=40)
    dq_expected = np.array([0.0, 5.0, 10.0], dtype=np.float64)
    zp_err = float(np.max(np.abs(dq - dq_expected)))

    # 4. Full asymmetric roundtrip error.
    x_asym = rng.uniform(low=-3.0, high=7.0, size=64)
    x_hat, _, zp_rt = roundtrip(x_asym, symmetric=False)
    rt_max_err = float(np.max(np.abs(x_hat - x_asym)))

    # 5. Phase-2 Constraint Shift: heavy-tailed outlier activation spike.
    base_acts = rng.uniform(-4.0, 4.0, size=256)
    outliers = np.array([-500.0, -120.0, 120.0, 500.0], dtype=np.float64)
    spike_vec = np.concatenate([base_acts, outliers])

    q_spike_i8 = quantize_int8(spike_vec, scale=0.05, zero_point=0)
    spike_i8_sat = bool(
        int(q_spike_i8[-4]) == -128
        and int(q_spike_i8[-3]) == -128
        and int(q_spike_i8[-2]) == 127
        and int(q_spike_i8[-1]) == 127
    )
    q_spike_u8 = quantize_uint8(spike_vec, scale=0.05, zero_point=40)
    spike_u8_sat = bool(
        int(q_spike_u8[-4]) == 0
        and int(q_spike_u8[-3]) == 0
        and int(q_spike_u8[-2]) == 255
        and int(q_spike_u8[-1]) == 255
    )

    asym_spike = np.concatenate([rng.uniform(-2.0, 6.0, size=64), np.array([-20.0, 50.0])])
    s_spike, _ = compute_qparams(asym_spike, symmetric=False)
    expected_s_spike = (float(np.max(asym_spike)) - float(np.min(asym_spike))) / 255.0
    spike_scale_err = float(abs(s_spike - expected_s_spike))
    x_spike_hat, _, _ = roundtrip(asym_spike, symmetric=False)
    spike_finite = bool(np.all(np.isfinite(x_spike_hat)))
    spike_rt_err = float(np.max(np.abs(x_spike_hat - asym_spike))) if spike_finite else 999.0
    spike_signs_ok = bool(x_spike_hat[-2] < 0.0 and x_spike_hat[-1] > 0.0)

    return {
        "scale_err": scale_err,
        "zp_u8": int(zp_u8),
        "int8_clipped": int8_clipped,
        "uint8_clipped": uint8_clipped,
        "q_int8": [int(v) for v in q_int8],
        "q_uint8": [int(v) for v in q_uint8],
        "zp_err": zp_err,
        "rt_max_err": rt_max_err,
        "zp_rt": int(zp_rt),
        "spike_i8_sat": spike_i8_sat,
        "spike_u8_sat": spike_u8_sat,
        "spike_scale_err": spike_scale_err,
        "spike_finite": spike_finite,
        "spike_rt_err": spike_rt_err,
        "spike_signs_ok": spike_signs_ok,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
