## What goes wrong in practice

**The same user on both sides.** Fraud rows from one user look alike. With plain random folds a flexible model recognizes the user, so the biggest model gains the most from the leak and the ranking changes.

**Scaling before splitting.** The mean and standard deviation of all rows already contain the test rows. The effect is often small, which is why it goes unnoticed.

**Picking the top score.** `large-boosting` has the best average precision, but it needs 400 operations per prediction and the budget is 150. Among the models that fit, `small-boosting` is clearly ahead of the single tree and the linear model.

## Why a tolerance?
Scores on five folds are noisy. If two models are within the noise, the cheaper one is the better choice: it is faster, smaller and easier to explain. Fix the tolerance before you see the results, or it becomes a way to justify a favourite.

## Why average precision?
About four rows in five are not fraud. A model that never flags anything would still be 80% accurate.
