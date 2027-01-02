# The Quantized Model That Wrapped Around

A post-training quantization utility passed its symmetric, in-range unit test. After deploying asymmetric `uint8` activations to serving, three severe numerical failures appeared:

1. Asymmetric `uint8` scales were twice as large as they should be, wasting half the representable range.
2. Outlier activations wrapped around modulo 256 instead of saturating at the integer boundaries (`-128`/`127` or `0`/`255`), turning large positive values strongly negative.
3. Dequantized asymmetric tensors carried a large constant bias equal to `zero_point * scale`.

## How it should behave

- `compute_qparams(tensor, symmetric=False)` must compute `scale = (max_val - min_val) / 255.0` for unsigned `uint8` quantization (keeping `127.0` for symmetric `int8`).
- `quantize_int8()` must clip rounded integers to `[-128, 127]` before casting to `np.int8`, and `quantize_uint8()` must clip to `[0, 255]` before casting to `np.uint8`.
- `dequantize(q, scale, zero_point)` must compute `(q - zero_point) * scale`.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an `AssertionError` on each single-bug version.

### 2. Patch
Fix the three bugs in `calibration.py`, `quantize.py`, and `dequantize.py` without changing `ops.py` or public signatures.
