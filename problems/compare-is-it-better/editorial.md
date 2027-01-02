## Why pair the models?
Both models see the same rows, and they mostly agree: easy rows are easy for both. Only the rows where they disagree carry information. Resampling the two models separately throws that away and makes the interval much wider, so real gains look like noise.

## Why correct for six tries?
At `alpha = 0.05`, each candidate that is no better has a 5% chance of looking different. Over six candidates the chance that at least one does is about `1 - 0.95^6 = 26%`. Holm's method keeps that overall chance at 5%, and it finds more real gains than simply multiplying every p-value by six.

## Reading the result
- **`wide`** is clearly better, and by enough to matter.
- **`seeded`** has a raw p-value below 0.05. After the correction it is unclear: this is the lucky one.
- **`patched`** is significantly better, yet the gain is under one point. Being sure of a tiny gain does not make it worth a release.
- **`pruned`** is significantly worse.

Significance tells you whether a difference is real. `min_gain` decides whether it matters. You need both.
