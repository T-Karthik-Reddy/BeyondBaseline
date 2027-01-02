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
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
