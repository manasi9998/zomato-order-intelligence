"""Part E drift detection: reference = data/train.csv, compared with (a) data/test.csv and (b) a deliberately shifted copy of the test set.

Run from the repo root:  PYTHONPATH=. python scripts/partE_drift.py
Updates the 'drift' block of reports/partE_serving_and_responsible_ai.md.
"""
import random

import numpy as np
import pandas as pd

from mlops.drift import drift_table, shifted_copy, weather_counts
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
REPORT = "reports/partE_serving_and_responsible_ai.md"
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL = {"prep_time_min"}            # excluded by the leakage register (actual kitchen time is not known at order time)

ref = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
shifted, heavy_before, heavy_after = shifted_copy(test)
na = drift_table(ref, test, NUMERIC, NOT_MODEL)
nb = drift_table(ref, shifted, NUMERIC, NOT_MODEL)
print("(a) train vs test"); print(na.to_string(index=False))
print("(b) train vs shifted test"); print(nb.to_string(index=False))
assert (na.loc[na["feature"] != "weather (4 categories)", "PSI"] <= 0.2).all() and na["PSI"].max() <= 0.2
assert nb.set_index("feature").loc["distance_km", "PSI"] > 0.2

wc = pd.DataFrame({"category": ["clear", "rain", "heavy_rain", "missing"], "reference (train)": weather_counts(ref["weather"]),
                   "test": weather_counts(test["weather"]), "shifted test": weather_counts(shifted["weather"])})
body = f"""## 5. Drift detection (2 marks)

Reference: `data/train.csv` ({len(ref)} rows, missing values ignored for the numeric tests; for weather a missing value is its own category: {int(ref['weather'].isna().sum())} of {len(ref)} reference rows and {int(test['weather'].isna().sum())} of {len(test)} test rows are missing). For each of the six numeric inputs I compute the two-sample Kolmogorov-Smirnov test and the Population Stability Index (10 bins with the reference quantiles as edges, duplicate edges dropped for features with few distinct values, 1e-4 added to empty bins; PSI = sum (actual share - expected share) x ln(actual share / expected share)). `prep_time_min` is excluded from the models by the leakage register but still monitored as a data input. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. `promo_used` has two values, all quantile edges collapse and it is a single bin, whose PSI is 0 by definition.

### (a) Reference vs the real test set

{md_table(na)}

### (b) Reference vs a shifted copy of the test set

The shifted copy adds 4 km to `distance_km` and relabels rows of every other weather value (including missing weather) as `heavy_rain`, chosen at random with seed 42, until heavy rain is exactly 25% of the rows (rounded): {heavy_before} of {len(test)} rows were heavy rain, so {heavy_after - heavy_before} rows were relabelled to reach {heavy_after}.

{md_table(wc)}

{md_table(nb)}

The unshifted test set shows no PSI above 0.2 for any input, as expected for a random split of the same data; the shifted copy shows significant drift in `distance_km` (PSI {nb.set_index('feature').loc['distance_km', 'PSI']:.2f}) and in the weather mix (PSI {nb.iloc[-1]['PSI']:.2f}), which is what the monitor must catch.

**Retraining rule.** Investigate whenever any model input has PSI above 0.1 for two consecutive weekly windows, and retrain (then re-run the release gates) when any model feature has PSI above 0.2, or when the cancel-risk precision-recall AUC or the ETA RMSE measured on recent labelled orders falls below the gate thresholds. Drift alone does not prove the model is wrong, so a PSI alarm triggers an investigation first and labelled performance decides whether to retrain.
"""
update_section(REPORT, "drift", body, title="# Part E - Serving, MLOps, monitoring and responsible AI",
               order=("api", "packaging", "gates", "monitoring", "drift", "responsible"))
print("Updated the drift block of", REPORT)
