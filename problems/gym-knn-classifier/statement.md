# Vectorized K-Nearest Neighbors

Implement `knn_predict(X_train, y_train, X_test, k)` returning integer class predictions of shape `(N_test,)`.

- Use Euclidean distance between each test point and every training point.
- Select the `k` closest neighbors and return the majority class (break ties by choosing the smallest class index).
