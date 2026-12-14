"""Part C: three abnormal-basket detectors and their scoring against the injected truth."""
import numpy as np
from sklearn.ensemble import IsolationForest


def zscore_flags(x, threshold=3.0):
    x = np.asarray(x, dtype=float)
    return np.abs((x - x.mean()) / x.std()) > threshold


def iqr_flags(x):
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)


def isolation_forest_flags(X, contamination, seed=42):
    return IsolationForest(contamination=contamination, random_state=seed).fit_predict(X) == -1


def score(flagged, truth):
    flagged, truth = np.asarray(flagged, bool), np.asarray(truth, bool)
    tp = int((flagged & truth).sum())
    n_flag = int(flagged.sum())
    precision = tp / n_flag if n_flag else 0.0
    recall = tp / int(truth.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": n_flag, "true positives": tp, "precision": precision, "recall": recall, "F1": f1}
