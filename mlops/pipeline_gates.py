"""Release gates. Three gates, each returns (passed, reasons); the script exits with a non-zero status if any gate fails.

    PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--test data/test.csv] [--min-minority-share 0.05]

1. data-quality gate  (on the training file): no missing values after the pipeline's imputation, the exact expected feature count,
   a binary `cancelled` target, no constant feature, minority-class share >= --min-minority-share.
2. model gate:  ETA test RMSE at least 30% below the baseline; cancel-risk PR-AUC at least twice the positive rate; no NaN probabilities.
3. output gate: cancel-risk labels only 0 or 1; ETA predictions all positive.

The minority-share threshold is a parameter (default 5%): it is a data-quality screen, not a law of nature, so for a naturally rare event
(real cancellation rates can be 1-2%) it is relaxed on purpose rather than rejecting good data, while model quality is still guarded by the PR-AUC gate.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import MODEL_COLUMNS, build_features, make_freq_counts

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MATRIX_COLUMNS = {"eta": 30, "cancel": 35}     # preprocessed feature counts of the saved pipelines (drop='first' vs full one-hot)


def _load_models():
    return joblib.load(ROOT / "models" / "eta_pipeline.joblib"), joblib.load(ROOT / "models" / "cancel_pipeline.joblib")


def data_quality_gate(train, min_minority_share=0.05):
    reasons, ok = [], True
    eta, cancel = _load_models()
    feats = build_features(train, make_freq_counts(train))
    if feats.shape[1] != len(MODEL_COLUMNS):
        ok = False; reasons.append(f"FAIL feature count {feats.shape[1]} != expected {len(MODEL_COLUMNS)}")
    else:
        reasons.append(f"ok   raw feature count = {feats.shape[1]} (expected {len(MODEL_COLUMNS)})")
    for name, pipe in (("eta", eta), ("cancel", cancel)):
        X = np.asarray(pipe[:-1].transform(train), dtype=float)
        if np.isnan(X).any():
            ok = False; reasons.append(f"FAIL {name}: missing values remain after the pipeline's imputation")
        if X.shape[1] != EXPECTED_MATRIX_COLUMNS[name]:
            ok = False; reasons.append(f"FAIL {name}: {X.shape[1]} preprocessed columns, expected {EXPECTED_MATRIX_COLUMNS[name]}")
        else:
            reasons.append(f"ok   {name}: no missing values after imputation, {X.shape[1]} preprocessed columns (expected {EXPECTED_MATRIX_COLUMNS[name]})")
    if not set(train["cancelled"].dropna().unique()) <= {0, 1} or train["cancelled"].isna().any():
        ok = False; reasons.append("FAIL target `cancelled` is not binary 0/1")
    else:
        reasons.append("ok   target `cancelled` is binary")
    constant = [c for c in MODEL_COLUMNS if feats[c].nunique(dropna=True) <= 1]
    if constant:
        ok = False; reasons.append(f"FAIL constant feature column(s): {constant}")
    else:
        reasons.append("ok   no constant feature")
    share = float(min(train["cancelled"].mean(), 1 - train["cancelled"].mean()))
    if share < min_minority_share:
        ok = False; reasons.append(f"FAIL minority-class share {share:.3f} < {min_minority_share}")
    else:
        reasons.append(f"ok   minority-class share {share:.3f} >= {min_minority_share}")
    return ok, reasons


def model_gate(train, test):
    reasons, ok = [], True
    eta, cancel = _load_models()
    base = np.full(len(test), train["delivery_time_min"].mean())
    rmse_base = mean_squared_error(test["delivery_time_min"], base) ** 0.5
    p_eta = eta.predict(test)
    rmse = mean_squared_error(test["delivery_time_min"], p_eta) ** 0.5
    red = 1 - rmse / rmse_base
    if red < 0.30:
        ok = False; reasons.append(f"FAIL ETA RMSE {rmse:.3f} is only {red:.1%} below baseline {rmse_base:.3f} (need >= 30%)")
    else:
        reasons.append(f"ok   ETA RMSE {rmse:.3f} is {red:.1%} below baseline {rmse_base:.3f} (need >= 30%)")
    p = cancel.predict_proba(test)[:, 1]
    pr, rate = average_precision_score(test["cancelled"], p), float(test["cancelled"].mean())
    if pr < 2 * rate:
        ok = False; reasons.append(f"FAIL cancel PR-AUC {pr:.3f} < 2 x positive rate {2 * rate:.3f}")
    else:
        reasons.append(f"ok   cancel PR-AUC {pr:.3f} >= 2 x positive rate {2 * rate:.3f}")
    if np.isnan(p).any() or np.isnan(p_eta).any():
        ok = False; reasons.append("FAIL NaN in predictions")
    else:
        reasons.append("ok   no NaN in predicted probabilities or ETAs")
    return ok, reasons


def output_gate(test):
    reasons, ok = [], True
    eta, cancel = _load_models()
    thr = json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        ok = False; reasons.append("FAIL cancel-risk labels outside {0, 1}")
    else:
        reasons.append(f"ok   cancel-risk labels only 0/1 (values seen: {sorted(set(labels.tolist()))})")
    p_eta = eta.predict(test)
    if not (p_eta > 0).all():
        ok = False; reasons.append(f"FAIL {(p_eta <= 0).sum()} non-positive ETA prediction(s)")
    else:
        reasons.append(f"ok   all {len(p_eta)} ETA predictions positive (min {p_eta.min():.2f} min)")
    return ok, reasons


def run_all(train_path, test_path, min_minority_share):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    gates = [("data-quality gate", data_quality_gate(train, min_minority_share)), ("model gate", model_gate(train, test)),
             ("output gate", output_gate(test))]
    all_ok = True
    for name, (ok, reasons) in gates:
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for r in reasons:
            print("   ", r)
        all_ok &= ok
    print("RELEASE GATES:", "PASS" if all_ok else "FAIL")
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    a = ap.parse_args()
    sys.exit(0 if run_all(a.train, a.test, a.min_minority_share) else 1)
