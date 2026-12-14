"""Part B feature engineering shared by training AND serving (one code path => no training-serving skew).

build_features(df, freq_counts) is always the FIRST step of a saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
freq_counts = {restaurant_id: number of TRAINING orders}; it is stored inside the pickled pipeline and is
never recomputed from new data. (It uses no target, so computing it once on the whole training set is fine.)

Only the columns in MODEL_COLUMNS leave this function: the leakage register is enforced here, because
anything not returned (order_id, cancelled, refund_issued, delivery_time_min, prep_time_min ...) cannot reach a model.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

SEED = 42
RESTAURANTS_PATH = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"

NUMERIC = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
           "hour_sin", "hour_cos", "is_peak", "dist_x_rain",
           "rest_rating", "rest_avg_prep_min", "rest_price_tier", "rest_freq"]
CATEGORICAL = ["weather", "payment_mode", "city", "cuisine", "distance_band"]
MODEL_COLUMNS = NUMERIC + CATEGORICAL

# distance bands: short < 3 km, medium 3 to < 6 km, long >= 6 km (also used for the segment analysis)
BAND_EDGES = [-np.inf, 3.0, 6.0, np.inf]
BAND_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)


def distance_band(distance):
    band = pd.cut(distance, bins=BAND_EDGES, labels=BAND_LABELS, right=False).astype(object)
    return pd.Series(band, index=distance.index).fillna("missing")


def build_features(df, freq_counts):
    """Raw order frame -> model feature frame (see MODEL_COLUMNS)."""
    df = df.reset_index(drop=True)
    rest = _restaurants()[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]].rename(
        columns={"rating": "rest_rating", "avg_prep_min": "rest_avg_prep_min", "price_tier": "rest_price_tier"})
    out = df.merge(rest, on="restaurant_id", how="left")          # (a) join restaurants.csv

    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    out["is_peak"] = ((ts.dt.hour >= 19) & (ts.dt.hour <= 21)).astype(int)   # (b) peak flag, 19-21 inclusive
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)                           # (c) cyclical hour
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)   # (d) frequency encoding
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * rain                            # (e) interaction
    out["distance_band"] = distance_band(out["distance_km"])                  # (e) binned feature
    return out[MODEL_COLUMNS]


def make_freq_counts(train):
    return train["restaurant_id"].value_counts().to_dict()


def eta_validation_split(train):
    """The one ETA validation split (80/20, seed 42) reused for every val_rmse, the RF comparison and XGB early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def make_preprocessor(linear=False, scale=True):
    """Imputation, scaling and one-hot, all fitted on training data only.
    linear=True -> OneHotEncoder(drop='first') so the design matrix with an intercept has full column rank."""
    num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scale", StandardScaler()))
    cat = [("impute", SimpleImputer(strategy="most_frequent")),
           ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num), NUMERIC), ("cat", Pipeline(cat), CATEGORICAL)])


def make_pipeline(model, freq_counts, linear=False, scale=True):
    """build_features -> preprocessing -> model. The single code path that transforms data."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear=linear, scale=scale)),
        ("model", model),
    ])
