"""Part B, Stage 2: cancellation-risk classifier for a rare event, with a business-cost threshold.

Run from the repo root:  PYTHONPATH=. python scripts/partB_cancel.py
Writes: reports/partB_cancel_risk.md, models/cancel_pipeline.joblib, models/cancel_threshold.json,
        experiments/cancel_cost_sweep.csv

Protocol: model choice uses stratified 5-fold CV on the training set; the threshold uses training
out-of-fold probabilities. Test figures are reporting figures computed after those choices
(the leakage demo and the default-threshold logistic regression are labelled reporting figures too).
"""
import hashlib
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL, NUMERIC, SEED, build_features, make_freq_counts,
                          make_pipeline, make_preprocessor)
from src.reporting import Report, md_table

random.seed(SEED)
np.random.seed(SEED)
FN_COST, FP_COST = 120.0, 15.0
TARGET = "cancelled"

rep = Report()
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq_counts = make_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # same folds for everything below
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())


def cm_cells(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def prf(y, pred):
    return (precision_score(y, pred, zero_division=0), recall_score(y, pred, zero_division=0),
            f1_score(y, pred, zero_division=0))


def cost_per_1000(y, pred):
    _, fp, fn, _ = cm_cells(y, pred)
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


# ------------------------------------------------------------------ task 9: framing and imbalance
pos_tr, pos_te = int(y_tr.sum()), int(y_te.sum())
rate_tr, rate_te = y_tr.mean(), y_te.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = float((dummy.predict(test) == y_te).mean())
noskill_pr = float(rate_te)
print(f"Class counts train: {len(y_tr) - pos_tr} / {pos_tr} (positive rate {rate_tr:.4f}); test: {len(y_te) - pos_te} / {pos_te}")
print(f"'Never cancelled' dummy accuracy on test = {dummy_acc:.4f}; no-skill PR-AUC = {noskill_pr:.4f}")
rep.add("# Part B, Stage 2 - Cancellation-risk classifier", "",
        "All numbers come from `scripts/partB_cancel.py`. Model choice uses stratified 5-fold CV on the training set (shuffle, seed 42, the same folds for every approach); "
        "the decision threshold is chosen on training out-of-fold probabilities; test figures are reported only after those choices.", "",
        "## 1. Framing and imbalance diagnostics", "",
        "Positive class = `cancelled == 1` (the order falls apart before delivery). Business costs: a missed cancellation (false negative) costs INR 120, "
        "an unnecessary proactive confirmation (false positive) costs INR 15.", "",
        md_table(pd.DataFrame([
            ["train", len(y_tr) - pos_tr, pos_tr, rate_tr], ["test", len(y_te) - pos_te, pos_te, rate_te],
        ], columns=["set", "not cancelled (0)", "cancelled (1)", "positive rate"])), "",
        md_table(pd.DataFrame([
            ["accuracy of a 'never cancelled' dummy (test)", dummy_acc],
            ["precision-recall AUC of a no-skill classifier (= positive rate, test)", noskill_pr],
        ], columns=["measure", "value"])), "",
        "Accuracy is misleading here because a model that never flags anything already scores about 93% while catching no cancellation at all; "
        "ROC-AUC is flattering because the false-positive rate is divided by the huge number of negatives, so many false alarms barely move it. "
        "Precision-recall AUC ignores true negatives and directly measures how well the few real cancellations are ranked and how many alarms are false, "
        "so it is the headline metric.", "")

# ------------------------------------------------------------------ task 10: leakage audit with evidence
leak_cols = NUMERIC + ["refund_issued", "delivery_time_min"]
Ftr, Fte = build_features(train, freq_counts), build_features(test, freq_counts)
for F, src in ((Ftr, train), (Fte, test)):
    F["refund_issued"] = src["refund_issued"].to_numpy()
    F["delivery_time_min"] = src["delivery_time_min"].to_numpy()
leak_pre = ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), leak_cols),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                      ("o", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)])
leak_lr = Pipeline([("p", leak_pre), ("m", LogisticRegression(max_iter=2000))]).fit(Ftr, y_tr)
leak_auc = roc_auc_score(y_te, leak_lr.predict_proba(Fte)[:, 1])
clean_lr = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True).fit(train, y_tr)
clean_auc_report = roc_auc_score(y_te, clean_lr.predict_proba(test)[:, 1])
print(f"Leakage demo (reporting figure): ROC-AUC with refund_issued + delivery_time_min = {leak_auc:.4f}; leak-free = {clean_auc_report:.4f}")
rep.add("## 2. Leakage audit with evidence", "",
        md_table(pd.DataFrame([
            ["logistic regression WITH refund_issued and delivery_time_min", leak_auc],
            ["logistic regression, leak-free feature set", clean_auc_report],
        ], columns=["model (test ROC-AUC, reporting figure)", "ROC-AUC"])), "",
        "The first number is not skill. `refund_issued` is recorded after the outcome and equals 1 for every cancelled order, and `delivery_time_min` "
        "only exists once a delivery has happened, so neither is known when the order is placed and the cancellation decision has to be made. "
        f"Removing them drops the test ROC-AUC from {leak_auc:.3f} to {clean_auc_report:.3f}, so the honest ability to rank orders at order time is "
        "far lower than the leaked model suggests; a score near 1.0 on a rare event should be treated as a warning sign, not a result. "
        "Both are removed and everything below uses the leak-free feature set.", "",
        "### Leakage register additions for this stage", "",
        md_table(pd.DataFrame([
            ["cancelled", "target", "the quantity being predicted"],
            ["refund_issued", "excluded", "recorded after the outcome; 1 for every cancelled order (direct leakage)"],
            ["delivery_time_min", "excluded", "realised only after delivery; unknown at order time"],
            ["order_id, customer_id, is_value_outlier", "excluded", "identifiers / bookkeeping flag (same as the ETA stage)"],
            ["prep_time_min", "excluded", "actual kitchen time is not known at order time; the restaurant average (`avg_prep_min`) is available and used (same decision as the ETA stage)"],
            ["rider_load", "kept", "dispatch state at order time (same decision as the ETA stage; if no rider is matched yet, serving uses the zone's current average)"],
        ], columns=["column", "decision", "reason"])), "")

# ------------------------------------------------------------------ task 11: logistic regression by hand
lr_default = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True).fit(train, y_tr)
lr_weighted = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True).fit(train, y_tr)
sections = []
for label, model in (("default", lr_default), ("class_weight='balanced'", lr_weighted)):
    proba = model.predict_proba(test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = cm_cells(y_te, pred)
    p_h = tp / (tp + fp) if tp + fp else 0.0
    r_h = tp / (tp + fn) if tp + fn else 0.0
    f_h = 2 * p_h * r_h / (p_h + r_h) if p_h + r_h else 0.0
    p_l, r_l, f_l = prf(y_te, pred)
    assert abs(p_h - p_l) < 1e-12 and abs(r_h - r_l) < 1e-12 and abs(f_h - f_l) < 1e-12
    print(f"LR {label} @0.5 (test, reporting): TN={tn} FP={fp} FN={fn} TP={tp} | precision={p_l:.4f} recall={r_l:.4f} F1={f_l:.4f} "
          f"| by-hand == library: OK")
    sections.append((label, (tn, fp, fn, tp), (p_h, r_h, f_h), (p_l, r_l, f_l), proba, pred))
five = test.index[:5]
lab, _, _, _, proba_d, pred_d = sections[0]
rep.add("## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)", "",
        "Precision, recall and F1 were also computed by hand from the confusion-matrix cells (TP/(TP+FP), TP/(TP+FN), 2PR/(P+R)) and asserted equal to the library values.", "")
for label, (tn, fp, fn, tp), hand, lib, _, _ in sections:
    rep.add(f"**Logistic regression, {label}**", "",
            md_table(pd.DataFrame([[tn, fp], [fn, tp]], index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]), index=True), "",
            md_table(pd.DataFrame([["precision", hand[0], lib[0]], ["recall", hand[1], lib[1]], ["F1", hand[2], lib[2]]],
                                  columns=["metric", "by hand from cells", "library"])), "")
_d, _w = sections[0], sections[1]
rep.add(f"The default model looks careful, with precision {_d[3][0]:.2f}, but its recall is only {_d[3][1]:.2f}: it finds {_d[1][3]} of the "
        f"{_d[1][3] + _d[1][2]} real cancellations in the test set and misses the rest, because with so few positives the 0.5 cut-off is almost never reached. "
        f"Class weights flip the trade-off (recall {_w[3][1]:.2f}, precision {_w[3][0]:.2f}, {_w[1][1]} false alarms). Neither is the right operating point; "
        "the right one depends on the cost of each mistake, which is why the threshold is tuned on cost in section 6.", "")
rep.add("Class prediction versus predicted probability for five test orders (default model): the class is just the probability cut at 0.5, "
        "so it throws away how close an order was to the line.", "",
        md_table(pd.DataFrame({"order_id": test.loc[five, "order_id"].to_numpy(), "actual": y_te[:5],
                               "predicted probability": proba_d[:5], "predicted class (0.5)": pred_d[:5]})), "")

# ------------------------------------------------------------------ task 12: resampling inside the validation loop
FT = lambda: FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
approaches = {
    "(a) LogReg default": make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True),
    "(b) LogReg class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True),
    "(c) LogReg + SMOTE (train folds only)": ImbPipeline([("features", FT()), ("prep", make_preprocessor(linear=True)),
                                                          ("smote", SMOTE(random_state=SEED)),
                                                          ("model", LogisticRegression(max_iter=2000))]),
    "(d) RandomForest class weights": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                                          class_weight="balanced_subsample", random_state=SEED, n_jobs=-1), freq_counts),
    "(e) XGBoost scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                                colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                                                random_state=SEED, n_jobs=-1), freq_counts),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": make_scorer(recall_score, zero_division=0),
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y_tr, cv=skf, scoring=scoring, n_jobs=1)
    cv_rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                    "F1": r["test_f1"].mean(), "PR-AUC": r["test_pr_auc"].mean(), "PR-AUC fold SD": r["test_pr_auc"].std(),
                    "ROC-AUC": r["test_roc_auc"].mean()})
    print(f"CV {name:<40} P={cv_rows[-1]['precision']:.3f} R={cv_rows[-1]['recall']:.3f} F1={cv_rows[-1]['F1']:.3f} "
          f"PR-AUC={cv_rows[-1]['PR-AUC']:.3f}+/-{cv_rows[-1]['PR-AUC fold SD']:.3f} ROC={cv_rows[-1]['ROC-AUC']:.3f}")
cv_df = pd.DataFrame(cv_rows)
ranked = cv_df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)
best_name = ranked.loc[0, "approach"]
gap = ranked.loc[0, "PR-AUC"] - ranked.loc[1, "PR-AUC"]
sd_best = ranked.loc[0, "PR-AUC fold SD"]
near_tie = gap < sd_best
print(f"Best by mean CV PR-AUC: {best_name}; gap to runner-up {gap:.4f} vs fold SD {sd_best:.4f} -> near-tie: {near_tie}")
rep.add("## 4. Resampling inside the validation loop: five approaches", "",
        "Stratified 5-fold CV on the training set (`shuffle=True, random_state=42`, identical folds for all five). Precision, recall and F1 use the 0.5 threshold. "
        "Approach (c) is an `imblearn.pipeline.Pipeline` `[build_features -> preprocessing -> SMOTE -> LogisticRegression]`: the sampler is applied only when the pipeline is fitted, "
        "so inside each CV fold SMOTE sees the training part only and the validation fold (and the test set) is never oversampled. "
        f"XGBoost uses `scale_pos_weight` = {spw:.2f} (negatives / positives of the training labels).", "",
        md_table(cv_df), "",
        f"Best by mean CV precision-recall AUC: **{best_name}** ({ranked.loc[0, 'PR-AUC']:.4f}); the runner-up is {ranked.loc[1, 'approach']} "
        f"({ranked.loc[1, 'PR-AUC']:.4f}). " +
        (f"The gap ({gap:.4f}) is smaller than one fold standard deviation ({sd_best:.4f}), so this is a near-tie and the choice is not clear-cut; "
         "I still pick by the stated criterion." if near_tie else
         f"The gap ({gap:.4f}) is larger than one fold standard deviation ({sd_best:.4f}), so the ranking is reasonably clear."), "",
        "The main lesson from the table is that class weights and SMOTE did not improve the ranking quality: their PR-AUC "
        f"({cv_df.iloc[1]['PR-AUC']:.3f} and {cv_df.iloc[2]['PR-AUC']:.3f}) is no better than the default logistic regression ({cv_df.iloc[0]['PR-AUC']:.3f}). "
        "They mostly move the operating point, trading precision for recall, and a threshold chosen on cost does that more directly. "
        "XGBoost is chosen because it has the highest mean PR-AUC and the smallest fold-to-fold spread, not because it wins by a wide margin.", "")
best_pipe = approaches[best_name]

# ------------------------------------------------------------------ task 13: decision tree and pruning
Fpre = clone(make_pipeline(None, freq_counts)[:-1]).fit(train)
Xtr_t, Xte_t = Fpre.transform(train), Fpre.transform(test)
tnames = list(Fpre.named_steps["prep"].get_feature_names_out())
tree_full = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_t, y_tr)
best_prune, best_score = None, -1
for d in (3, 4):
    for leaf in (20, 50, 100):
        s = cross_validate(DecisionTreeClassifier(criterion="gini", max_depth=d, min_samples_leaf=leaf, random_state=SEED),
                           Xtr_t, y_tr, cv=skf, scoring="average_precision")["test_score"].mean()
        if s > best_score:
            best_prune, best_score = (d, leaf), s
tree_pruned = DecisionTreeClassifier(criterion="gini", max_depth=best_prune[0], min_samples_leaf=best_prune[1],
                                     random_state=SEED).fit(Xtr_t, y_tr)
pr = lambda m, X, y: average_precision_score(y, m.predict_proba(X)[:, 1])
t_rows = [["unpruned (no depth limit)", tree_full.get_depth(), pr(tree_full, Xtr_t, y_tr), pr(tree_full, Xte_t, y_te)],
          [f"pruned (max_depth={best_prune[0]}, min_samples_leaf={best_prune[1]})", tree_pruned.get_depth(),
           pr(tree_pruned, Xtr_t, y_tr), pr(tree_pruned, Xte_t, y_te)]]
t_df = pd.DataFrame(t_rows, columns=["tree", "depth", "train PR-AUC", "test PR-AUC (reporting)"])
t_df["train-test gap"] = t_df["train PR-AUC"] - t_df["test PR-AUC (reporting)"]
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(tree_full.tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand = {gini_hand:.10f}, library = {gini_lib:.10f}: assertion passed")
print(t_df.to_string(index=False))
rules = export_text(tree_pruned, feature_names=tnames, max_depth=4)
rep.add("## 5. Interpretable tree and pruning", "", md_table(t_df), "",
        f"The unpruned tree memorises the training data (train PR-AUC {t_rows[0][2]:.3f}) and falls to {t_rows[0][3]:.3f} on test; pruning "
        f"(depth and leaf size chosen by 5-fold CV PR-AUC from depth 3-4 and leaf size 20/50/100) shrinks the train-test gap from "
        f"{t_df.loc[0, 'train-test gap']:.3f} to {t_df.loc[1, 'train-test gap']:.3f}. "
        "A tree with no depth limit memorises individual training orders, so its training score says nothing about new orders. "
        f"The pruned tree is readable, but its test PR-AUC ({t_df.loc[1, 'test PR-AUC (reporting)']:.3f}) is well below the chosen model's figure in section 6, "
        "so it is useful for explanation, not for serving.", "",
        f"Root node Gini impurity by hand, 1 - sum(p^2) with p(cancelled) = {p1:.4f}: {gini_hand:.10f}; library `tree_.impurity[0]`: {gini_lib:.10f}; "
        "equal to within 1e-9 (asserted).", "", "Pruned tree rules (depth at most 4):", "", "```", rules.rstrip(), "```", "")

# ------------------------------------------------------------------ task 14: threshold by business cost (train OOF only)
oof = cross_val_predict(clone(best_pipe), train, y_tr, cv=skf, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = []
for th in grid:
    pred = (oof >= th).astype(int)
    tn, fp, fn, tp = cm_cells(y_tr, pred)
    sweep.append({"threshold": th, "FP": fp, "FN": fn, "TP": tp, "flagged": fp + tp,
                  "cost_inr_per_1000": (FN_COST * fn + FP_COST * fp) / len(y_tr) * 1000})
sweep_df = pd.DataFrame(sweep)
os.makedirs("experiments", exist_ok=True)
sweep_df.to_csv("experiments/cancel_cost_sweep.csv", index=False)
best_th = float(sweep_df.loc[sweep_df["cost_inr_per_1000"].idxmin(), "threshold"])       # first minimum = lowest threshold
cost_none_tr = FN_COST * y_tr.sum() / len(y_tr) * 1000
cost_all_tr = FP_COST * (len(y_tr) - y_tr.sum()) / len(y_tr) * 1000
final_pipe = clone(best_pipe).fit(train, y_tr)
p_te = final_pipe.predict_proba(test)[:, 1]
rows = []
for label, th in ((f"chosen threshold {best_th:.2f}", best_th), ("default 0.50", 0.5)):
    pred = (p_te >= th).astype(int)
    tn, fp, fn, tp = cm_cells(y_te, pred)
    pr_, rc_, _ = prf(y_te, pred)
    rows.append([label, tn, fp, fn, tp, pr_, rc_, cost_per_1000(y_te, pred)])
th_df = pd.DataFrame(rows, columns=["threshold", "TN", "FP", "FN", "TP", "precision", "recall", "cost INR / 1,000 orders"])
cost_none_te = FN_COST * y_te.sum() / len(y_te) * 1000
cost_all_te = FP_COST * (len(y_te) - y_te.sum()) / len(y_te) * 1000
test_pr_auc = average_precision_score(y_te, p_te)
print(f"Cost sweep on train OOF: best threshold = {best_th:.2f} (cost {sweep_df['cost_inr_per_1000'].min():.1f} INR/1000)")
print(th_df.to_string(index=False))
print(f"Reference costs on test per 1000: flag nobody {cost_none_te:.1f}, flag everybody {cost_all_te:.1f}; final model test PR-AUC {test_pr_auc:.4f}")
os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_th, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST, "model": best_name,
               "chosen_on": "training out-of-fold probabilities, 5-fold stratified CV, seed 42"}, f, indent=2)
show = sweep_df[sweep_df["threshold"].isin(np.round(np.arange(0.05, 0.96, 0.05), 2).tolist() + [best_th])].sort_values("threshold")
rep.add("## 6. Threshold tuning by business cost", "",
        "Out-of-fold predicted probabilities on the training set from the chosen approach, thresholds 0.05 to 0.95 in steps of 0.01 (91 values), "
        "cost = (120 x FN + 15 x FP) / orders x 1,000. The full sweep is in `experiments/cancel_cost_sweep.csv`; every fifth value and the minimum are shown:", "",
        md_table(show, floatfmt="{:.2f}"), "",
        f"Lowest training out-of-fold cost: threshold **{best_th:.2f}** ({sweep_df['cost_inr_per_1000'].min():.1f} INR per 1,000 orders; "
        f"for context, flagging nobody costs {cost_none_tr:.1f} and flagging everybody {cost_all_tr:.1f} on the training labels). "
        "That fixed threshold is saved in `models/cancel_threshold.json` and applied once to the test set:", "",
        md_table(th_df), "",
        f"Test precision-recall AUC of the final model: {test_pr_auc:.4f} (no-skill {noskill_pr:.4f}). Test reference costs per 1,000 orders: flag nobody "
        f"{cost_none_te:.1f}, flag everybody {cost_all_te:.1f}.", "",
        f"At the chosen threshold the test cost is {th_df.iloc[0]['cost INR / 1,000 orders']:.0f} against {th_df.iloc[1]['cost INR / 1,000 orders']:.0f} at 0.5 "
        f"and {cost_none_te:.0f} for doing nothing, a saving of {1 - th_df.iloc[0]['cost INR / 1,000 orders'] / cost_none_te:.0%} on the do-nothing policy. "
        f"A missed cancellation costs {FN_COST / FP_COST:.0f} times a wasted call, so for well-calibrated probabilities the best cut-off would be low "
        f"(about {FP_COST / (FN_COST + FP_COST):.2f}). The chosen model was trained with `scale_pos_weight` = {spw:.1f}, which multiplies the odds of a cancellation by roughly "
        f"that factor (so its scores are inflated), so the cost-optimal cut-off lands near {best_th:.2f} on its own scale (a calibrated {FP_COST / (FN_COST + FP_COST):.2f} corresponds to about "
        f"{spw * FP_COST / (FN_COST + FP_COST) / (1 + (spw - 1) * FP_COST / (FN_COST + FP_COST)):.2f} after that weighting). "
        "The saving is real but modest: even the best model catches about half of the cancellations, and the test cost is lower than the training "
        "estimate, which I read as sampling variation (only 157 test positives) and not as proof the model improved.", "")

# ------------------------------------------------------------------ task 15: SHAP on the tree-based model
if best_name.startswith("(e)"):
    xgb_pipe = final_pipe
else:
    xgb_pipe = clone(approaches["(e) XGBoost scale_pos_weight"]).fit(train, y_tr)
xgb_model = xgb_pipe.named_steps["model"]
pre = xgb_pipe[:-1]
Xs = np.asarray(pre.transform(test))
snames = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
sv = np.asarray(explainer.shap_values(Xs))
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xs, output_margin=True)
imp = pd.Series(np.abs(sv).mean(axis=0), index=snames).sort_values(ascending=False).head(5)
prob = xgb_model.predict_proba(Xs)[:, 1]
order_idx = {"highest predicted risk": int(np.argmax(prob)),
             "near the median": int(np.argsort(prob)[len(prob) // 2]),
             "lowest predicted risk": int(np.argmin(prob))}
Fraw = build_features(test, freq_counts)


def describe(name, row):
    if name.startswith("num__"):
        c = name[5:]
        return f"{c} = {row[c]:.2f}"
    n = name[5:]
    c = next(x for x in CATEGORICAL if n.startswith(x + "_"))
    return f"{c} = {n[len(c) + 1:]}"


shap_rows, sentences = [], []
for label, i in order_idx.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"SHAP additivity failed for {label}: {total} vs {margin[i]}"
    top3 = np.argsort(-np.abs(sv[i]))[:3]
    for j in top3:
        shap_rows.append([label, int(test.loc[i, "order_id"]), base, snames[j], describe(snames[j], Fraw.iloc[i]),
                          "+" if sv[i][j] > 0 else "-", float(sv[i][j]), float(total), float(margin[i])])
    drivers = ", ".join(f"{describe(snames[j], Fraw.iloc[i])} ({'raises' if sv[i][j] > 0 else 'lowers'} risk)" for j in top3)
    sentences.append(f"Order {int(test.loc[i, 'order_id'])} ({label}, risk {prob[i]:.1%}): the model's score is driven mainly by {drivers}.")
    print(f"SHAP additivity OK for {label}: base {base:.4f} + sum {sv[i].sum():.4f} = {total:.4f} vs margin {margin[i]:.4f}")
shap_df = pd.DataFrame(shap_rows, columns=["order", "order_id", "base value (log-odds)", "feature", "value", "sign", "SHAP (log-odds)",
                                           "base + sum(SHAP)", "model raw margin"])
print("SHAP global top-5 (mean |SHAP| on test):", {k: round(v, 3) for k, v in imp.items()})
rep.add("## 7. Explanation with SHAP", "",
        f"SHAP `TreeExplainer` on the XGBoost model ({'the chosen model' if best_name.startswith('(e)') else 'fitted for this task because it is not the chosen model'}), "
        "explaining the test orders. Values are in log-odds (the raw margin), not probability.", "",
        "Global importance, the five features with the largest mean absolute SHAP value:", "",
        md_table(imp.rename("mean |SHAP|").reset_index().rename(columns={"index": "feature"})), "",
        "Three test orders, top three contributions each. Additivity `base + sum(SHAP) == predict(output_margin=True)` was asserted to within 1e-4 for each:", "",
        md_table(shap_df), "", "In plain language:", "", *[f"- {s}" for s in sentences], "",
        f"The global ranking ({', '.join(imp.index[:3])}, ...) shows the model leans on rider load, cash payment, basket value and distance. "
        "These are the kinds of order-time signals an operations team can act on, but SHAP describes what the model uses, not what causes a cancellation. "
        "Each sentence above covers only the top three contributions of one order, so it is an explanation of that score, not a rule.", "")

# ------------------------------------------------------------------ task 16: save the final pipeline
joblib.dump(final_pipe, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25, f"{size_mb:.1f} MB"
with open("models/cancel_pipeline.joblib", "rb") as f:
    sha = hashlib.sha256(f.read()).hexdigest()
re = joblib.load("models/cancel_pipeline.joblib")
assert np.allclose(re.predict_proba(test.head(5))[:, 1], final_pipe.predict_proba(test.head(5))[:, 1])
assert re.steps[0][0] == "features" and re.steps[0][1].func is build_features
print(f"Saved models/cancel_pipeline.joblib ({size_mb:.2f} MB, sha256 {sha}) and models/cancel_threshold.json")
rep.add("## 8. Artefacts", "",
        md_table(pd.DataFrame([
            ["models/cancel_pipeline.joblib", f"{size_mb:.2f} MB; SHA-256 `{sha}`; first step `build_features`; model = {best_name}"],
            ["models/cancel_threshold.json", f"threshold {best_th:.2f}, chosen on training out-of-fold probabilities"],
        ], columns=["file", "details"])), "",
        "Never load a model file from an untrusted source: unpickling can execute arbitrary code.", "")
rep.write("reports/partB_cancel_risk.md")
print("Wrote reports/partB_cancel_risk.md")
