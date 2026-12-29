# Editorial: Why Bias Correction Matters in Adam

At step `t = 1` with `beta2 = 0.999`, raw `v_1 = 0.001 * g²`, which is `1000×` smaller than `g²`. Without dividing by `(1 - 0.999¹)`, the effective step size explodes by `√1000 ≈ 31.6×` on the very first step! Bias correction keeps step magnitudes well-calibrated across both early and late training.
