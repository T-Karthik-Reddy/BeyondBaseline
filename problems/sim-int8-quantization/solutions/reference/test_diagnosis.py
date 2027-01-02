import numpy as np

from calibration import compute_qparams
from dequantize import dequantize
from quantize import quantize_int8, quantize_uint8


def run_diagnosis():
    # 1. Unsigned uint8 scale must divide by 255, not 127.
    t = np.array([0.0, 255.0], dtype=np.float64)
    scale, zp = compute_qparams(t, symmetric=False)
    assert np.isclose(scale, 1.0, atol=1e-6) and zp == 0, f"bad uint8 qparams: scale={scale}, zp={zp}"

    # 2. Out-of-range values must clip instead of wrapping around.
    q_hi = quantize_int8(np.array([10.0, -10.0]), scale=0.05, zero_point=0)
    assert int(q_hi[0]) == 127 and int(q_hi[1]) == -128, f"int8 overflow wrap-around: {q_hi}"
    qu_hi = quantize_uint8(np.array([100.0, -5.0]), scale=0.1, zero_point=10)
    assert int(qu_hi[0]) == 255 and int(qu_hi[1]) == 0, f"uint8 overflow wrap-around: {qu_hi}"

    # 3. Dequantization must subtract asymmetric zero_point.
    q = np.array([50, 100, 150], dtype=np.uint8)
    dq = dequantize(q, scale=0.1, zero_point=50)
    assert np.allclose(dq, np.array([0.0, 5.0, 10.0]), atol=1e-6), f"zero_point ignored: {dq}"


if __name__ == "__main__":
    run_diagnosis()
