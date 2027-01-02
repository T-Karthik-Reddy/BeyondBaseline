import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def _transform(X: np.ndarray, scaler: StandardScaler, poly: PolynomialFeatures) -> np.ndarray:
    return poly.transform(scaler.transform(X))


def train_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Compact high-F1 solution: degree-2 features + L2 LogisticRegression + CV threshold."""
    scaler = StandardScaler()
    poly = PolynomialFeatures(degree=2, include_bias=False)

    X_s = scaler.fit_transform(X_train)
    X_p = poly.fit_transform(X_s)

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in skf.split(X_p, y_train):
        m = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        m.fit(X_p[tr], y_train[tr])
        oof[va] = m.predict_proba(X_p[va])[:, 1]

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.75, 51):
        score = f1_score(y_train, (oof >= thr).astype(np.int64), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)

    final_model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
    final_model.fit(X_p, y_train)
    probs = final_model.predict_proba(_transform(X_test, scaler, poly))[:, 1]
    preds = (probs >= best_thr).astype(np.int64)

    artifact = {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "coef": final_model.coef_.astype(np.float32),
        "intercept": final_model.intercept_.astype(np.float32),
        "threshold": best_thr,
    }
    return {
        "preds": preds,
        "probs": probs,
        "artifact": artifact,
        "model_bytes": len(pickle.dumps(artifact)),
    }
