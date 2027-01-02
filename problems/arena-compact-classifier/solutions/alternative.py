import pickle
import numpy as np
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def train_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Alternative compact model: regularized Quadratic Discriminant Analysis (generative)."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_train)

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=11)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for tr, va in skf.split(X_s, y_train):
        m = QuadraticDiscriminantAnalysis(reg_param=0.02)
        m.fit(X_s[tr], y_train[tr])
        oof[va] = m.predict_proba(X_s[va])[:, 1]

    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.15, 0.65, 51):
        sc = f1_score(y_train, (oof >= thr).astype(np.int64), zero_division=0)
        if sc > best_f1:
            best_f1, best_thr = sc, float(thr)

    # Slight bias toward recall while keeping F1 high
    final_thr = min(best_thr, 0.30)

    qda = QuadraticDiscriminantAnalysis(reg_param=0.02)
    qda.fit(X_s, y_train)
    probs = qda.predict_proba(scaler.transform(X_test))[:, 1]
    preds = (probs >= final_thr).astype(np.int64)
    artifact = {
        "means": qda.means_.astype(np.float32),
        "rotations": [r.astype(np.float32) for r in qda.rotations_],
        "scalings": [s.astype(np.float32) for s in qda.scalings_],
        "priors": qda.priors_.astype(np.float32),
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "thr": final_thr,
    }
    return {"preds": preds, "probs": probs, "artifact": artifact, "model_bytes": len(pickle.dumps(artifact))}
