"""Part B, Stage 1: delivery-time (ETA) regression.

Run from the repo root:  PYTHONPATH=. python scripts/partB_eta.py
Reads data/train.csv and data/test.csv (missing values kept; imputation happens inside the pipelines).
Writes: reports/partB_eta_model.md, experiments/experiment_log.csv, models/eta_pipeline.joblib

Protocol: nothing is chosen with the test set. Test metrics enter only (a) the baseline and a few
"reporting figures" in the report and (b) the single FINAL row of the experiment log.
"""
import hashlib
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (BAND_LABELS, CATEGORICAL, MODEL_COLUMNS, NUMERIC, SEED, build_features,
                          distance_band, eta_validation_split, make_freq_counts, make_pipeline)
from src.reporting import Report, md_table

random.seed(SEED)
np.random.seed(SEED)
SCORING = "neg_root_mean_squared_error"
TARGET = "delivery_time_min"


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def to_json(params):
    return json.dumps(params, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o))


rep = Report()
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq_counts = make_freq_counts(train)
fit80, val20 = eta_validation_split(train)           # THE ETA validation split (80/20, seed 42)
y_fit, y_val = fit80[TARGET].to_numpy(), val20[TARGET].to_numpy()
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
with open("data/train.csv", "rb") as f:
    DATA_VERSION = hashlib.sha256(f.read()).hexdigest()
print("data_version (sha256 of data/train.csv):", DATA_VERSION)

# ------------------------------------------------------------------ task 1: framing and baseline
baseline_pred = np.full(len(test), y_tr.mean())
baseline_rmse = rmse(y_te, baseline_pred)
target_rmse = 0.70 * baseline_rmse
print(f"Baseline (train mean = {y_tr.mean():.2f} min) test RMSE = {baseline_rmse:.3f}; 30% target = {target_rmse:.3f}")
rep.add("# Part B, Stage 1 - Delivery-time (ETA) regression", "",
        "All numbers come from `scripts/partB_eta.py`. The test set is never used to choose anything; it appears only in "
        "the baseline, in clearly labelled reporting figures, and in the single `FINAL` row of `experiments/experiment_log.csv`.", "",
        "## 1. Problem framing", "",
        md_table(pd.DataFrame([
            ["business brief", "show customers a delivery time they can trust"],
            ["target", "`delivery_time_min` (minutes from order to delivery)"],
            ["problem type", "supervised regression"],
            ["success metric", "RMSE in minutes (penalises large misses, the ones that make a customer lose trust)"],
            ["baseline", f"predict the training mean ({y_tr.mean():.2f} min) for every order"],
            ["baseline test RMSE (reporting figure)", f"{baseline_rmse:.3f} min"],
            ["success criterion", f"final test RMSE at least 30% below baseline, i.e. at most {target_rmse:.3f} min"],
        ], columns=["item", "value"])), "")

# ------------------------------------------------------------------ task 2: leakage register
rep.add("## 2. Features and leakage register", "",
        "`build_features(df, freq_counts)` (in `src/features.py`) joins `restaurants.csv`, extracts the hour and a peak-hour flag "
        "(19 to 21 inclusive), encodes the hour as sine/cosine, frequency-encodes `restaurant_id` from a dictionary of training-set "
        "order counts (unknown id -> 0), adds the interaction `dist_x_rain = distance_km x (weather is rain or heavy_rain)` and the "
        "binned feature `distance_band` (short < 3 km, medium 3 to < 6 km, long >= 6 km, `missing` when the distance is unknown). "
        "It is the first step of every saved pipeline, `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, "
        "so the counts travel inside the pickle and are never recomputed from new data. The counts use no target, so computing "
        "them once on the whole training set is acceptable. After it come imputation (median / most frequent), scaling and one-hot "
        "encoding, all fitted on training data only; `OneHotEncoder(handle_unknown=\"ignore\")` is used, with `drop=\"first\"` for the "
        "linear-family models.", "",
        f"Model features ({len(MODEL_COLUMNS)}): numeric = {', '.join(NUMERIC)}; categorical = {', '.join(CATEGORICAL)}.", "",
        "### Leakage register (columns of orders.csv not used as model input)", "",
        md_table(pd.DataFrame([
            ["order_id", "excluded", "pure identifier, no causal link to delivery time; would let a flexible model memorise rows"],
            ["customer_id", "excluded", "high-cardinality identifier; customer attributes are not part of this model"],
            ["restaurant_id", "used only indirectly", "never fed raw; it is used for the restaurants.csv join and for the training-frequency encoding"],
            ["order_ts", "used only indirectly", "reduced to hour, peak flag and sine/cosine of the hour; the raw timestamp is not a feature"],
            ["delivery_time_min", "target", "the quantity being predicted"],
            ["cancelled", "excluded", "outcome recorded after the order is placed (and a cancelled order has no real delivery); unknown when the estimate is shown"],
            ["refund_issued", "excluded", "recorded after the outcome and equal to 1 for every cancelled order; direct leakage"],
            ["prep_time_min", "excluded", "the actual kitchen time is only known once the food is prepared, after the estimate has to be shown. "
             "The restaurant's long-run average preparation time (`avg_prep_min` from restaurants.csv) is known in advance and is used instead"],
            ["rider_load", "kept", "orders already assigned to the rider is part of the dispatch state when the estimate is computed. "
             "If the estimate had to be shown before a rider is matched, serving would substitute the zone's current average load (documented risk)"],
            ["is_value_outlier", "excluded", "bookkeeping flag added in Part A; no information beyond order_value_inr"],
        ], columns=["column", "decision", "reason"])), "")

# helper: log an experiment -------------------------------------------------------
log_rows, candidates, val_by_run = [], {}, {}


def cv_stats(pipe):
    s = -cross_val_score(pipe, train, y_tr, cv=kf, scoring=SCORING, n_jobs=1)
    return float(s.mean()), float(s.std())


def val_rmse_of(pipe):
    p = clone(pipe).fit(fit80, y_fit)
    return rmse(y_val, p.predict(val20))


def log_run(run_id, name, pipe, params, notes="", cv=None):
    cv_m, cv_s = cv if cv is not None else cv_stats(pipe)
    v = val_rmse_of(pipe)
    log_rows.append({"run_id": run_id, "model": name, "data_version": DATA_VERSION, "params_json": to_json(params),
                     "cv_rmse_mean": cv_m, "cv_rmse_std": cv_s, "val_rmse": v,
                     "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes})
    candidates[run_id] = clone(pipe)
    val_by_run[run_id] = v
    print(f"  logged {run_id:<14} cv={cv_m:.3f}+/-{cv_s:.3f} val={v:.3f}")


def feature_names(pipe):
    return list(pipe.named_steps["prep"].get_feature_names_out())


# ------------------------------------------------------------------ task 3: linear and kNN
lin = make_pipeline(LinearRegression(), freq_counts, linear=True)
Xtr_lin = clone(lin[:-1]).fit(train).transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xtr_lin)), Xtr_lin])))
print(f"Design matrix (linear family, drop='first'): columns + intercept = {Xtr_lin.shape[1] + 1}, rank = {rank}")
assert rank == Xtr_lin.shape[1] + 1
print("Linear model:")
log_run("R01_linear", "LinearRegression", lin, {}, "baseline linear model")
lin_full = clone(lin).fit(train, y_tr)
names_lin = feature_names(lin_full)
coef = lin_full.named_steps["model"].coef_
scales = dict(zip(NUMERIC, lin_full.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_))
ohe = lin_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baseline_cat = {c: cats[0] for c, cats in zip(CATEGORICAL, ohe.categories_)}
coef_rows = []
for i in np.argsort(-np.abs(coef))[:3]:
    n = names_lin[i].split("__", 1)[1]
    if names_lin[i].startswith("num__"):
        meaning = (f"+1 unit of {n} adds {coef[i] / scales[n]:+.2f} min "
                   f"(= {coef[i]:+.2f} min per standard deviation, all else equal)")
    else:
        col = next(c for c in CATEGORICAL if n.startswith(c + "_"))
        meaning = (f"{n[len(col) + 1:]} is {coef[i]:+.2f} min versus the baseline category "
                   f"'{baseline_cat[col]}' of {col}, all else equal")
    coef_rows.append([names_lin[i], coef[i], meaning])
coef_df = pd.DataFrame(coef_rows, columns=["feature", "coefficient (min)", "meaning"])

knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq_counts, linear=True),
                        {"model__n_neighbors": list(range(3, 32, 2))}, cv=kf, scoring=SCORING, n_jobs=1, refit=False)
knn_grid.fit(train, y_tr)
knn_tab = pd.DataFrame({"k": [p["model__n_neighbors"] for p in knn_grid.cv_results_["params"]],
                        "mean CV RMSE": -knn_grid.cv_results_["mean_test_score"],
                        "std": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_tab.loc[knn_tab["mean CV RMSE"].idxmin(), "k"])
print(f"kNN best k = {best_k}")
print("kNN:")
knn_pipe = make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts, linear=True)
log_run("R02_knn", "KNeighborsRegressor", knn_pipe, {"n_neighbors": best_k}, "k chosen by 5-fold CV")
_c = coef_df.set_index("feature")["coefficient (min)"]
if set(_c.index) == {"cat__weather_heavy_rain", "num__distance_km", "cat__weather_rain"}:
    coef_comment = (f"Weather dominates the largest coefficients. Heavy rain adds about {_c['cat__weather_heavy_rain']:.1f} minutes compared with clear weather, "
                    f"rain about {_c['cat__weather_rain']:.1f}, and distance adds {_c['num__distance_km']:.1f} minutes per standard deviation. "
                    "This matches how a delivery business would expect time to behave, so the linear model is easy to explain.")
else:
    coef_comment = "The three largest coefficients are listed above; read each as a difference from its baseline category or per standard deviation."
rep.add("## 3. Linear and distance-based models", "",
        f"Linear regression on the full-rank design: the preprocessed matrix has {Xtr_lin.shape[1]} columns and, with an intercept column, "
        f"`np.linalg.matrix_rank` = {rank} = {Xtr_lin.shape[1]} + 1 (full column rank, thanks to `drop=\"first\"`).", "",
        "Three largest coefficients by absolute value (numeric features are standardised, so their coefficients are minutes per standard deviation; "
        "a dummy's coefficient is a difference from its baseline category):", "", md_table(coef_df), "",
        coef_comment, "",
        "kNN (standardised features), k chosen from the odd values 3 to 31 by 5-fold CV (shuffled, seed 42) on the training set:", "",
        md_table(knn_tab), "", f"Chosen k = {best_k}.", "")

# ------------------------------------------------------------------ task 4: regularisation
alphas = np.logspace(-4, 2, 13)
reg_specs = {"Ridge": (Ridge(), "R03_ridge"), "Lasso": (Lasso(max_iter=20000), "R04_lasso"),
             "ElasticNet": (ElasticNet(l1_ratio=0.5, max_iter=20000), "R05_enet")}
reg_rows, best_alpha, lasso_zero = [], {}, []
for name, (est, rid) in reg_specs.items():
    gs = GridSearchCV(make_pipeline(est, freq_counts, linear=True), {"model__alpha": list(alphas)},
                      cv=kf, scoring=SCORING, n_jobs=1, refit=False).fit(train, y_tr)
    res = pd.DataFrame({"alpha": [p["model__alpha"] for p in gs.cv_results_["params"]],
                        "cv": -gs.cv_results_["mean_test_score"], "sd": gs.cv_results_["std_test_score"]})
    b = res.loc[res["cv"].idxmin()]
    best_alpha[name] = float(b["alpha"])
    reg_rows.append(res.set_index("alpha")["cv"].rename(name))
    print(f"{name}: best alpha = {b['alpha']:.4g} (cv rmse {b['cv']:.3f})")
    pipe_best = make_pipeline(est.set_params(alpha=b["alpha"]), freq_counts, linear=True)
    log_run(rid, name, pipe_best, {"alpha": float(b["alpha"]), **({"l1_ratio": 0.5} if name == "ElasticNet" else {})},
            f"alpha from 13-value log grid 1e-4..1e2", cv=(float(b["cv"]), float(b["sd"])))
    if name == "Lasso":
        fitted = clone(pipe_best).fit(train, y_tr)
        c = fitted.named_steps["model"].coef_
        lasso_zero = [n for n, v in zip(feature_names(fitted), c) if v == 0.0]
        n_total = len(c)
reg_tab = pd.concat(reg_rows, axis=1).reset_index()
print(f"Lasso zeroes {len(lasso_zero)} of {n_total} coefficients: {lasso_zero}")
rep.add("## 4. Regularisation", "",
        "Penalty strength chosen by 5-fold CV over a logarithmic grid of 13 values from 1e-4 to 1e2 (mean CV RMSE per alpha; ElasticNet uses l1_ratio 0.5):", "",
        md_table(reg_tab, floatfmt="{:.4g}"), "",
        md_table(pd.DataFrame({"model": list(best_alpha), "chosen alpha": [f"{v:.4g}" for v in best_alpha.values()]})), "",
        f"At the chosen alpha Lasso sets exactly {len(lasso_zero)} of {n_total} coefficients to zero: "
        f"{', '.join(lasso_zero) if lasso_zero else 'none'}. A zeroed dummy means that category is no different from its baseline category; "
        "a zeroed numeric feature adds nothing once the others are in the model. In this data that is plausible: delivery time depends on a few physical factors "
        "(distance, weather, kitchen time, rider load), so who is ordering, how they pay or what they order adds little once those are known. Lasso can do this because its L1 penalty has corners on the axes, "
        "so the optimum often lands exactly at zero; Ridge's squared (L2) penalty is smooth and only shrinks coefficients toward zero without reaching it.", "")

# ------------------------------------------------------------------ task 5: tree ensembles
rf_oob = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                             random_state=SEED, n_jobs=-1), freq_counts)
rf_oob.fit(fit80, y_fit)
rf_model = rf_oob.named_steps["model"]
rf_val_r2 = r2_score(y_val, rf_oob.predict(val20))
rf_test_r2_report = r2_score(y_te, rf_oob.predict(test))             # reporting figure only
Xv_rf = rf_oob[:-1].transform(val20)
names_rf = feature_names(rf_oob)
imp_impurity = pd.Series(rf_model.feature_importances_, index=names_rf).sort_values(ascending=False).head(5)
perm = permutation_importance(rf_model, Xv_rf, y_val, n_repeats=5, random_state=SEED, n_jobs=1)
imp_perm = pd.Series(perm.importances_mean, index=names_rf).sort_values(ascending=False).head(5)
print(f"RF: OOB R2 = {rf_model.oob_score_:.4f}, val R2 = {rf_val_r2:.4f}, (reporting) test R2 = {rf_test_r2_report:.4f}")
print("RF top-5 impurity:", list(imp_impurity.index)); print("RF top-5 permutation:", list(imp_perm.index))
print("Random forest:")
log_run("R06_rf", "RandomForestRegressor", make_pipeline(
    RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=SEED, n_jobs=-1), freq_counts),
    {"n_estimators": 200, "min_samples_leaf": 10}, "OOB-scored forest (same params)")

pre_x = make_pipeline(None, freq_counts)[:-1]
pre_fitted = clone(pre_x).fit(fit80)
Xf, Xv = pre_fitted.transform(fit80), pre_fitted.transform(val20)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, eval_metric="rmse", random_state=SEED, n_jobs=-1)
xgb_es.fit(Xf, y_fit, eval_set=[(Xv, y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_es_val = rmse(y_val, xgb_es.predict(Xv))
print(f"XGBoost early stopping on the ETA validation split: best iteration = {best_iter}, val RMSE = {xgb_es_val:.3f}")
print("XGBoost (early-stopped size):")
xgb_params_es = dict(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8)
log_run("R07_xgb_es", "XGBRegressor", make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **xgb_params_es), freq_counts),
        xgb_params_es, f"n_estimators = best iteration + 1 from early stopping on the validation split")
rep.add("## 5. Tree ensembles", "",
        f"ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` -> {len(fit80)} fit rows / {len(val20)} validation rows. "
        "It is defined once in `src/features.py` and reused for every `val_rmse`, the forest comparison and XGBoost early stopping.", "",
        md_table(pd.DataFrame([
            ["random forest out-of-bag R2 (fit on the 80% part)", rf_model.oob_score_],
            ["random forest R2 on the 20% ETA validation split", rf_val_r2],
            ["random forest R2 on the test set (reporting figure only)", rf_test_r2_report],
        ], columns=["measure", "value"])), "",
        f"The out-of-bag and validation R-squared values are close ({rf_model.oob_score_:.3f} vs {rf_val_r2:.3f}), so the forest is not overfitting "
        "and the out-of-bag estimate is a trustworthy stand-in for held-out performance when no spare data is available.", "",
        f"XGBoost (learning rate 0.05, depth 4, early stopping with patience 50 evaluated on the same validation split): best iteration = {best_iter}, "
        f"validation RMSE = {xgb_es_val:.3f}. Early stopping is used only for this fit, never inside cross-validation.", "",
        "Five most important features of the random forest (computed on the 80% fit / 20% validation split):", "",
        "Impurity-based importance:", "", md_table(imp_impurity.rename("importance").reset_index().rename(columns={"index": "feature"})), "",
        "Permutation importance (validation split, 5 repeats, drop in R2):", "",
        md_table(imp_perm.rename("importance").reset_index().rename(columns={"index": "feature"})), "",
        "The two rankings can disagree because impurity importance is computed on the training data and favours features with many split points, "
        "and it splits credit between correlated features, whereas permutation importance measures the loss of accuracy on held-out data when one feature is scrambled. "
        + (f"Here the two rankings agree on the same five features in the same order, led by `{imp_impurity.index[0]}` "
           f"({imp_impurity.iloc[0]:.0%} of the impurity importance); with one dominant feature there is little room to disagree."
           if list(imp_impurity.index) == list(imp_perm.index) else
           "Here the two rankings differ in the order or membership of the top five, as the tables show."), "")

# ------------------------------------------------------------------ task 6: tuning and tracking
print("Grid search (random forest):")
rf_base = make_pipeline(RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1), freq_counts)
gs_rf = GridSearchCV(rf_base, {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [5, 10, 20]},
                     cv=kf, scoring=SCORING, n_jobs=1, refit=False).fit(train, y_tr)
for i, p in enumerate(gs_rf.cv_results_["params"], 1):
    log_run(f"G{i:02d}_rf_grid", "RandomForestRegressor", clone(rf_base).set_params(**p),
            {k.split("__")[1]: v for k, v in p.items()} | {"n_estimators": 150}, "GridSearchCV config (exhaustive grid, 9 configs)",
            cv=(-float(gs_rf.cv_results_["mean_test_score"][i - 1]), float(gs_rf.cv_results_["std_test_score"][i - 1])))
print("Randomised search (XGBoost, 20 sampled configurations):")
xgb_base = make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1), freq_counts)
dist = {"model__n_estimators": randint(150, 600), "model__max_depth": randint(3, 8),
        "model__learning_rate": loguniform(0.02, 0.2), "model__subsample": [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": randint(1, 10),
        "model__reg_lambda": loguniform(0.5, 20)}
rs_xgb = RandomizedSearchCV(xgb_base, dist, n_iter=20, cv=kf, scoring=SCORING, n_jobs=1, refit=False,
                            random_state=SEED).fit(train, y_tr)
for i, p in enumerate(rs_xgb.cv_results_["params"], 1):
    log_run(f"S{i:02d}_xgb_random", "XGBRegressor", clone(xgb_base).set_params(**p),
            {k.split("__")[1]: v for k, v in p.items()}, "RandomizedSearchCV config (20 sampled)",
            cv=(-float(rs_xgb.cv_results_["mean_test_score"][i - 1]), float(rs_xgb.cv_results_["std_test_score"][i - 1])))

# ------------------------------------------------------------------ final selection (CV only) and the one test evaluation
log_df = pd.DataFrame(log_rows)
best = log_df.loc[log_df["cv_rmse_mean"].idxmin()]
best_id = best["run_id"]
final_pipe = clone(candidates[best_id]).fit(train, y_tr)
p_te = final_pipe.predict(test)
t_rmse, t_mae, t_r2 = rmse(y_te, p_te), float(mean_absolute_error(y_te, p_te)), float(r2_score(y_te, p_te))
final_row = {"run_id": "FINAL", "model": best["model"], "data_version": DATA_VERSION, "params_json": best["params_json"],
             "cv_rmse_mean": best["cv_rmse_mean"], "cv_rmse_std": best["cv_rmse_std"], "val_rmse": val_by_run[best_id],
             "test_rmse": t_rmse, "test_mae": t_mae, "test_r2": t_r2,
             "notes": f"chosen = lowest cv_rmse_mean among logged runs ({best_id}); refit on the whole training set"}
log_df = pd.concat([log_df, pd.DataFrame([final_row])], ignore_index=True)
os.makedirs("experiments", exist_ok=True)
log_df.to_csv("experiments/experiment_log.csv", index=False)
reduction = 1 - t_rmse / baseline_rmse
print(f"Chosen run {best_id}: cv {best['cv_rmse_mean']:.3f}; FINAL test RMSE = {t_rmse:.3f}, MAE = {t_mae:.3f}, R2 = {t_r2:.4f}")
print(f"RMSE reduction vs baseline = {reduction:.1%} (target >= 30%): {'MET' if reduction >= 0.30 else 'NOT MET'}")

top = log_df[log_df.run_id != "FINAL"].sort_values("cv_rmse_mean").head(8)[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
rep.add("## 6. Validation protocol, tuning and experiment tracking", "",
        "Protocol: every model is scored by 5-fold shuffled CV on the training set (seed 42) and by a fit on the 80% part scored on the 20% ETA "
        "validation split. A `GridSearchCV` (random forest, 3 depths x 3 leaf sizes = 9 configurations) and a `RandomizedSearchCV` "
        "(XGBoost, 20 sampled configurations) were run; every configuration is logged. XGBoost early stopping is never used inside a cross-validated estimator. "
        f"`experiments/experiment_log.csv` has {len(log_df) - 1} runs plus one `FINAL` row; `data_version` is the SHA-256 of `data/train.csv` "
        f"(`{DATA_VERSION}`).", "",
        "Eight best runs by mean CV RMSE:", "", md_table(top), "",
        f"The chosen model is **{best['model']}** ({best_id}), selected by the lowest mean CV RMSE ({best['cv_rmse_mean']:.3f}); "
        "its parameters are in the `FINAL` row. It was refit on the whole training set and evaluated once on the test set.", "",
        f"A regularised linear model beat the best XGBoost run (mean CV RMSE {best['cv_rmse_mean']:.2f} vs {log_df.loc[log_df['model'] == 'XGBRegressor', 'cv_rmse_mean'].min():.2f}). "
        "I think this is because `data/generate_data.py` builds delivery time as a linear formula in distance, preparation time, rider load, weather and the peak-hour flag "
        "plus noise, so flexible tree models have nothing extra to learn. On real data with strong interactions I would expect trees to do better, "
        "so this result should not be read as 'linear models are better'.", "",
        "### Final result and success criterion", "",
        md_table(pd.DataFrame([
            ["baseline test RMSE (min)", baseline_rmse],
            ["target: at most (min)", target_rmse],
            ["FINAL test RMSE (min)", t_rmse], ["FINAL test MAE (min)", t_mae], ["FINAL test R2", t_r2],
            ["reduction vs baseline", f"{reduction:.1%}"],
            ["criterion (>= 30%)", "MET" if reduction >= 0.30 else "NOT MET"],
        ], columns=["quantity", "value"])), "")

# ------------------------------------------------------------------ task 7: residual and segment analysis
res = y_te - p_te
dist_te = test["distance_km"]
band = distance_band(dist_te)
seg_rows = [["all test orders", len(test), rmse(y_te, p_te), float(res.std())]]
for c in sorted(test["city"].unique()):
    m = (test["city"] == c).to_numpy()
    seg_rows.append([f"city: {c}", int(m.sum()), rmse(y_te[m], p_te[m]), float(res[m].std())])
band_std = {}
for b in BAND_LABELS:
    m = (band == b).to_numpy()
    band_std[b] = float(res[m].std())
    seg_rows.append([f"distance: {b}", int(m.sum()), rmse(y_te[m], p_te[m]), band_std[b]])
mm = (band == "missing").to_numpy()
seg_rows.append(["distance missing", int(mm.sum()), rmse(y_te[mm], p_te[mm]), float(res[mm].std())])
seg = pd.DataFrame(seg_rows, columns=["segment", "orders", "RMSE (min)", "residual SD (min)"])
widening = band_std["short"] < band_std["medium"] < band_std["long"]
worst = seg.iloc[1:][seg.iloc[1:]["segment"] != "distance missing"].sort_values("RMSE (min)").iloc[-1]
print(f"Residuals (actual - predicted): mean {res.mean():.3f}, SD {res.std():.3f}; {int(mm.sum())} test orders have missing distance")
print("RMSE by band:", {b: round(rmse(y_te[(band == b).to_numpy()], p_te[(band == b).to_numpy()]), 3) for b in BAND_LABELS})
rep.add("## 7. Residual and segment analysis (test set, final model)", "",
        f"Residual = actual - predicted. Mean = {res.mean():.3f} min, standard deviation = {res.std():.3f} min. "
        "Distance bands: short < 3 km, medium 3 to < 6 km, long >= 6 km; orders with unknown distance fall in no band and get their own row.", "",
        md_table(seg), "",
        ("The spread of errors widens with distance (residual SD " + " < ".join(f"{band_std[b]:.2f}" for b in BAND_LABELS) + " min for short, medium, long). "
         "A single point estimate therefore overstates certainty for long trips; the app should show a range that widens with distance."
         if widening else
         "In these bands the spread of errors does not widen steadily with distance (residual SD "
         + ", ".join(f"{b} {band_std[b]:.2f}" for b in BAND_LABELS) + " min); the app can use a similar margin for all distances."), "",
        f"In plain terms: a typical estimate is off by about {t_mae:.1f} minutes (MAE), and large misses are around {t_rmse:.1f} minutes (RMSE), "
        f"a {1 - t_rmse / baseline_rmse:.0%} improvement on the {baseline_rmse:.1f}-minute baseline.", "",
        f"Limitations: the least reliable segment is orders with a missing distance, where the RMSE is {rmse(y_te[mm], p_te[mm]):.1f} minutes "
        f"({int(mm.sum())} test orders), because the model falls back on the typical distance and loses its strongest feature. "
        f"Among the segments with a known distance, `{worst['segment']}` is weakest (RMSE {worst['RMSE (min)']:.2f} min). "
        "The app should therefore ask for the address before showing an estimate. The model also cannot see unusual events (road closures, "
        "restaurant delays beyond the average preparation time), and it is trained on synthetic data from one 4-month window.", "")

# ------------------------------------------------------------------ task 8: artefact
os.makedirs("models", exist_ok=True)
joblib.dump(final_pipe, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
with open("models/eta_pipeline.joblib", "rb") as f:
    model_sha = hashlib.sha256(f.read()).hexdigest()
loaded = joblib.load("models/eta_pipeline.joblib")
first5 = test.head(5)
pred5 = loaded.predict(first5)
assert np.allclose(pred5, final_pipe.predict(first5))
assert loaded.steps[0][0] == "features" and loaded.steps[0][1].func is build_features
print(f"Saved models/eta_pipeline.joblib: {size_mb:.2f} MB, sha256 {model_sha}")
print("Reloaded pipeline predictions for 5 test rows:", np.round(pred5, 2).tolist())
rep.add("## 8. Artefact", "",
        md_table(pd.DataFrame([
            ["file", "models/eta_pipeline.joblib"], ["size", f"{size_mb:.2f} MB (limit 25 MB), saved with `joblib.dump(..., compress=3)`"],
            ["SHA-256", f"`{model_sha}`"], ["first step", "`build_features` via `FunctionTransformer(..., kw_args={'freq_counts': ...})`"],
            ["reload check", f"loaded and predicted 5 rows of data/test.csv: {np.round(pred5, 2).tolist()}"],
        ], columns=["item", "value"])), "",
        "Security note: a joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.", "")
rep.write("reports/partB_eta_model.md")
print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv")
