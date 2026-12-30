# Editorial: Gradient Boosting from Stumps

**One stump.** With each side predicting its mean, the squared error is `Σr² − (S_L² / n_L + S_R² / n_R)`. The first part does not depend on the split, so only the second part needs to be compared. Running sums give it for every position after one sort.

**Boosting.** Each round fits the residuals, which are the negative gradient of the squared error. For another loss, such as log loss, you replace the residuals with that loss's gradient and the rest stays the same.

## Common mistakes
- **Splitting equal values.** If a cut falls inside a group of equal values, the rows cannot really be separated that way. The error looks lower in training than the stump can reach.
- **Forgetting the learning rate in `predict`.** Training looks fine and the predictions are far off.
- **Fitting `y` instead of the residuals.** Every round then learns the same stump.

## In practice
- The order of the rows by feature never changes, so it can be computed once and reused in every round. The alternative solution does this.
- A smaller `lr` with more rounds usually generalizes better, at a higher cost.
- Stumps cannot model interactions between features. A tree of depth `d` can combine up to `d` of them.
- LightGBM goes further and groups feature values into bins, so it only tries a few hundred thresholds.
