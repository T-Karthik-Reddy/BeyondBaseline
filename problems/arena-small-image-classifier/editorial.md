# Editorial: Small Image Classifier

## Core Intuition
The starter k-NN classifier hits ~0.94 accuracy by storing all 1,500 raw `14 × 14` training images (2,309 KB). Raw pixels are **not translation-invariant**: shifting a shape by two pixels alters its vector, forcing k-NN to memorize copies at every position and causing a linear model on raw pixels to collapse to ~0.53 accuracy. Encoding shift invariance in the **features** lets a tiny linear model generalize in ~4 KB.

## Exact Solution Walkthrough
`solutions/reference.py` combines two translation-invariant descriptors:
1. **Log Fourier magnitudes:** `np.log1p(np.abs(np.fft.rfft2(images, s=(16, 16))))`. Shifting an image multiplies frequency bins by unit-magnitude phase factors, leaving `|F(u, v)|` unchanged. Padding to `16 × 16` speeds up the FFT, and `log1p` compresses dynamic range.
2. **Sorted row and column sums:** `np.sort(images.sum(axis=1), axis=1)` and `np.sort(images.sum(axis=2), axis=1)`. Summing collapses one axis and sorting removes the other, cleanly separating concentrated bar shapes from spread-out shapes like squares and circles.

Training fits `LogisticRegression(C=0.05, max_iter=500)` on standardized features, then **folds scaling into the weights**: `w_eff = coef / std` and `b_eff = intercept - w_eff @ mean`. Exporting only `w_eff` and `b_eff` in `float32` shrinks the pickled model to ~4 KB (Gold cap: 20 KB).

`solutions/alternative.py` uses FFT **autocorrelation** (Wiener-Khinchin theorem) plus sorted projections with shrinkage `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`.

## Tradeoffs & Complexity
- **Nearest neighbor:** ~0.94 accuracy, 2,309 KB, `O(N_train × H × W)` per query.
- **Linear on pixels:** ~0.53 accuracy, ~10 KB.
- **Fourier magnitudes only:** ~0.91 accuracy, a few KB (dropping phase blurs shapes that share similar spatial frequencies, such as a plus versus a cross or rotated bars).
- **Fourier + sorted sums:** ~0.97 accuracy, ~4 KB, `O(H W log(H W) + C × F)` per image. At inference, `predict` computes one batched matrix multiply `_features(images) @ w.T + b` followed by `argmax`, avoiding both Python loops and sklearn object dispatch.

## Edge Cases & Failure Modes
- **Zero-variance bins:** Adding `1e-9` to `std` prevents `NaN` weights on constant frequency bins.
- **Border wrap-around:** Zero-padding `14 × 14` to `16 × 16` prevents circular aliasing at image edges in both FFT and autocorrelation.
- **High-frequency noise:** Strong L2 regularization (`C=0.05`) avoids memorizing noisy bins and stabilizes folded `float32` weights.

## Production Lessons
CNNs learn shift-equivariant filters when symmetries are complex, but when invariances are exact — sprites, industrial inspection, spectrograms — encoding them mathematically yields models orders of magnitude smaller, faster, and easier to audit.
