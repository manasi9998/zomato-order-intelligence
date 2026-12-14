"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share)
10 bins whose edges are the reference quantiles (duplicate edges dropped when a feature has few distinct values), 1e-4 added to empty bins.
Flags: PSI < 0.1 no drift, 0.1 to 0.2 monitor, > 0.2 significant drift.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def flag(psi_value):
    return "no drift" if psi_value < 0.1 else ("monitor" if psi_value <= 0.2 else "significant drift")


def _psi_from_counts(expected_counts, actual_counts):
    e = np.asarray(expected_counts, float) / np.sum(expected_counts)
    a = np.asarray(actual_counts, float) / np.sum(actual_counts)
    e = np.where(e == 0, EPS, e)
    a = np.where(a == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, cur, n_bins=10):
    """Returns (PSI, number of bins actually used). Missing values are ignored."""
    ref, cur = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    inner = edges[1:-1]                                     # bins are open-ended at both outer sides, so shifted data still lands somewhere
    used = len(inner) + 1
    if used == 1:
        return 0.0, 1                                       # a single bin: both shares are 1, PSI is 0 by definition
    exp = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=used)
    act = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=used)
    return _psi_from_counts(exp, act), used


def weather_counts(series):
    s = pd.Series(series)
    s = s.where(s.notna(), "missing")
    return np.array([(s == c).sum() for c in WEATHER_CATEGORIES])


def psi_weather(ref, cur):
    return _psi_from_counts(weather_counts(ref), weather_counts(cur)), len(WEATHER_CATEGORIES)


def drift_table(ref, cur, numeric, not_model_features=()):
    rows = []
    for c in numeric:
        ks = ks_2samp(pd.Series(ref[c]).dropna(), pd.Series(cur[c]).dropna())
        p, nb = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c, "bins used": nb, "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                     "PSI": p, "flag": flag(p), "note": "not a model feature" if c in not_model_features else "model feature"})
    pw, nb = psi_weather(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (4 categories)", "bins used": nb, "KS statistic": float("nan"), "KS p-value": float("nan"),
                 "PSI": pw, "flag": flag(pw), "note": "categorical, missing is its own category"})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42, heavy_share=0.25, distance_shift=4.0):
    """Test copy with distance_km + 4 and heavy_rain relabelled (random choice, seed 42) until it is exactly 25% of the rows (rounded)."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + distance_shift
    target = int(round(heavy_share * len(out)))
    current = int((out["weather"] == "heavy_rain").sum())
    candidates = np.flatnonzero((out["weather"] != "heavy_rain").to_numpy())        # includes the rows with missing weather
    pick = np.random.default_rng(seed).choice(candidates, size=target - current, replace=False)
    out.loc[out.index[pick], "weather"] = "heavy_rain"
    assert int((out["weather"] == "heavy_rain").sum()) == target
    return out, current, target
