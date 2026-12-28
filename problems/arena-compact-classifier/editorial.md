# Editorial: Pushing the Pareto Frontier

Many engineers reach straight for large tree ensembles (`RandomForest` with 300 trees = megabytes of pickle bytes and slow Python tree walks).

On this non-linear imbalanced problem, **interaction / radial features + regularized Logistic Regression + validation-tuned F1 threshold** achieves:
- **F1 ~0.88–0.90** (crushing the default linear baseline)
- **Model size < 5 KB** (100× smaller than a forest!)
- **Inference latency < 1×** of the reference run.

That illustrates the core Pareto Arena lesson: representation + objective-aligned thresholding often beats brute-force model capacity.
