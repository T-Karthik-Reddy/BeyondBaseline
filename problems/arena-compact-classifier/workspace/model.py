import numpy as np
from sklearn.linear_model import LogisticRegression


def train_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Starter baseline: unscaled Logistic Regression at threshold 0.50."""
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(np.int64)
    return {
        "preds": preds,
        "probs": probs,
        # The grader measures this plain numeric artifact directly. Returning
        # only a self-reported pickle size makes the untouched starter fail.
        "artifact": {
            "coef": model.coef_.astype(np.float32).tolist(),
            "intercept": model.intercept_.astype(np.float32).tolist(),
        },
    }
