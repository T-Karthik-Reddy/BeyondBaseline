# Editorial: Imbalanced Classification, Stratification & Alert-Budget Calibration

1. **The Accuracy Paradox**: When positives are 2% of traffic, a trivial all-negative classifier scores 98% accuracy. Always evaluate with PR-AUC, F1, Precision, and Recall at the operating threshold.
2. **Stratified 3-Way Splitting**: Sequential or unstratified slicing on ordered logs can starve validation or test splits of rare positive examples. Stratify both train/temp and val/test splits on `is_fraud`.
3. **Validation-Only Threshold Selection**: Tuning the operating threshold on training predictions overfits to training separation and breaks under probability shift. Always fit model weights on `train` and select the operating threshold on held-out `val`.
4. **Operational Alert Queue Caps**: Real fraud teams have fixed analyst capacity (`alert_rate <= 0.08`). Filter candidate thresholds to those satisfying `mean(val_probs >= t) <= max_alert_rate` before maximizing F1 or recall.
