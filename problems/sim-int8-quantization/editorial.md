# Editorial: The Quantized Model That Wrapped Around

Quantization bugs hide remarkably well behind a single symmetric test centered at zero with no outliers. When `zero_point == 0`, omitting `zero_point` has no effect; when values stay inside the calibrated range, missing clipping never overflows; and when `symmetric=True`, the buggy `uint8` branch never executes.

## Root Causes

**1. Wrong divisor for unsigned `uint8` calibration (`calibration.py`).**
Unsigned `uint8` spans 256 discrete levels from `0` to `255`, giving an interval width of `255`. The buggy code divided `(max_val - min_val)` by `127.0`—a copy-paste artifact from symmetric signed `int8` (`[-127, 127]`). That doubled the step size `scale`, forcing every activation into roughly `[0, 127]` and leaving the upper half of the `uint8` bit width unused. Quantization noise variance grows quadratically with `scale`, so halving resolution quadrupled quantization error across every layer using asymmetric activations.

**2. Missing saturation clipping before integer cast (`quantize.py`).**
Both `quantize_int8()` and `quantize_uint8()` called `.astype(np.int8)` / `.astype(np.uint8)` directly on rounded floating-point arrays without calling `np.clip()`. In NumPy and C, casting an out-of-range float to an 8-bit integer wraps modulo 256 instead of saturating. An outlier activation whose quantized value is `130` silently becomes `-126` in `int8`—reversing both its sign and magnitude. Even a single wrapped outlier inside a matrix multiplication can blow up logits and flip predicted classes.

**3. Omitted `zero_point` during dequantization (`dequantize.py`).**
Affine quantization encodes a real value as `q = clip(round(x / scale + zero_point), q_min, q_max)`. Its inverse must subtract the offset before scaling: `x_hat = (q - zero_point) * scale`. Returning `q * scale` introduced a systematic additive shift of `zero_point * scale` on every element. Because real-valued ReLU and shifted activations rarely have `zero_point == 0`, this bias accumulates layer by layer until predictions saturate.

## Production Failure Signature

In serving stacks (ONNX Runtime, TensorRT, custom kernels), these defects produce a telltale pattern:
- Accuracy drops sharply right after enabling asymmetric calibration while symmetric weight-only quantization looks fine (wrong `uint8` scale and omitted `zero_point`).
- Rare inputs with activation spikes produce catastrophic sign-flipped logits or NaNs downstream (wrap-around overflow).
- Mean prediction bias shifts monotonically across outputs even when input mean is unchanged (missing `zero_point` subtraction).

## Complexity and Performance

Replacing `127.0` with `255.0` is free (`O(1)`). Clipping adds one vectorized elementwise clamp (`O(n)`), which modern SIMD and GPU hardware fuse directly into the rounding/cast instruction at negligible cost. Subtracting `zero_point` adds a single `O(n)` subtraction, typically fused into the dequantization kernel.

## Prevention

1. Always test quantization round-trips on asymmetric distributions (positive-only, negative-only, and shifted ranges) with nonzero `zero_point`.
2. Explicitly feed extreme out-of-range inputs (for example `+/- 100 * scale`) into every quantization function and assert exact saturation at `q_min` and `q_max`.
3. Verify `scale` directly against `(max_val - min_val) / (q_max - q_min)` for both `int8` and `uint8` calibration paths.
