"""Part A: cleaning, outlier flagging and imputation for the raw orders table.

Rules that keep the pipeline leak-free:
  * clean_orders() uses only row-level rules (no statistic learned from data).
  * flag_outliers() and impute_train_test() learn their numbers from TRAIN only
    and apply them unchanged to TEST.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path=RAW_PATH):
    """keep_default_na=False keeps the text 'NA' until cleaning step 2;
    na_values=[''] still reads genuinely empty cells as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_count(df):
    """Total missing cells across the four columns that can be missing."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": missing_count(df)})


def _parse_ts(s):
    """Parse each of the two formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    dayfirst = s.str.contains("/", regex=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[dayfirst] = pd.to_datetime(s[dayfirst], format="%d/%m/%Y %H:%M")
    out[~dayfirst] = pd.to_datetime(s[~dayfirst], format="%Y-%m-%d %H:%M")
    return out


def clean_orders(df, log=None):
    """Apply cleaning steps 1-4 in order. If `log` is a list, a row per step is appended."""
    df = df.copy()
    _log(log, "raw", df)

    # step 1: exact duplicate rows, keep first
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1 remove duplicates", df)

    # step 2: standardise strings
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].astype("string").str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": pd.NA})
    df["city"] = df["city"].astype(object)
    df["weather"] = df["weather"].astype(object).where(df["weather"].notna(), np.nan)
    df["payment_mode"] = df["payment_mode"].astype(object)
    _log(log, "2 standardise strings", df)

    # step 3: types
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True).astype(float)
    )
    df["order_ts"] = _parse_ts(df["order_ts"])
    _log(log, "3 correct types", df)

    # step 4: impossible values (order_value_inr and items are NOT altered otherwise)
    df = df[(df["items"] != 0) & ~(df["distance_km"] < 0)].reset_index(drop=True)
    _log(log, "4 remove impossible values", df)
    return df


def check_clean(df):
    """Fail-loudly assertions that run after cleaning."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 present"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance present"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    return True


def flag_outliers(train, test):
    """is_value_outlier = 1 outside Q1-1.5*IQR .. Q3+1.5*IQR of order_value_inr, fences from TRAIN only.
    Rows are flagged, never removed or capped."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "lower": lo, "upper": hi}


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) learned on TRAIN only, applied to both."""
    train, test = train.copy(), test.copy()
    stats = {c: float(train[c].median()) for c in NUMERIC_IMPUTE}
    stats["weather"] = train["weather"].mode().iloc[0]
    for d in (train, test):
        for c, v in stats.items():
            d[c] = d[c].fillna(v)
    assert train[MISSING_COLS].isna().sum().sum() == 0, "train still has missing values"
    assert test[MISSING_COLS].isna().sum().sum() == 0, "test still has missing values"
    return train, test, stats
