# Editorial: Gini Impurity & Midpoint Thresholds

Gini impurity measures the probability of misclassifying a randomly chosen label if labeled randomly according to the node's class distribution:
```text
G(S) = 1 - Σ_c p_c²
```
Using midpoints between consecutive unique sorted values ensures maximum margin between adjacent training observations and guarantees every candidate split produces two non-empty children.
