## Hint 1: Conceptual
Affine quantization maps real numbers to integers with three coupled formulas: calibration sets the grid spacing (`scale`) and offset (`zero_point`), quantization rounds **and saturates** into the integer type, and dequantization inverts both `zero_point` and `scale`.

## Hint 2: Diagnostic
Test each step separately:
1. Calibrate `[0.0, 255.0]` with `symmetric=False` and check that `scale == 1.0`.
2. Quantize values far outside the representable range with both `quantize_int8` and `quantize_uint8` and check they saturate rather than wrap.
3. Dequantize `[50, 100, 150]` with `zero_point=50` and `scale=0.1` and check you recover `[0.0, 5.0, 10.0]`.

## Hint 3: Implementation
- In `calibration.py`, divide `(max_val - min_val)` by `255.0` in the asymmetric branch.
- In `quantize.py`, add `np.clip(q, -128, 127)` for `int8` and `np.clip(q, 0, 255)` for `uint8` before `.astype(...)`.
- In `dequantize.py`, return `(q_f - float(zero_point)) * float(scale)`.
