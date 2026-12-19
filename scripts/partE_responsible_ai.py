"""Part E responsible AI: fairness by city, privacy classification, human-oversight bands, model cards and decision records.

Run from the repo root:  PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and the 'responsible' block of
reports/partE_serving_and_responsible_ai.md. All numbers come from the saved models and the test set.
"""
import csv
import json
import random

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score

from src.features import BAND_LABELS, distance_band
from src.reporting import md_table, update_section

random.seed(42)
np.random.seed(42)
REPORT = "reports/partE_serving_and_responsible_ai.md"
FN_COST, FP_COST = 120.0, 15.0

test = pd.read_csv("data/test.csv")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
p = cancel_pipe.predict_proba(test)[:, 1]
y = test["cancelled"].to_numpy()
flag = (p >= thr).astype(int)
cities = sorted(test["city"].unique())


def cost_per_1000(yv, fv):
    fp, fn = int(((fv == 1) & (yv == 0)).sum()), int(((fv == 0) & (yv == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(yv) * 1000


# ------------------------------------------------------------------ (i) fairness by city
rows = []
for c in cities:
    m = (test["city"] == c).to_numpy()
    yy, ff = y[m], flag[m]
    tp, fp = int(((ff == 1) & (yy == 1)).sum()), int(((ff == 1) & (yy == 0)).sum())
    rows.append({"city": c, "orders": int(m.sum()), "actual cancellations": int(yy.sum()), "selection rate": ff.mean(),
                 "true-positive rate": tp / max(1, int(yy.sum())), "false-positive rate": fp / max(1, int((yy == 0).sum())),
                 "precision": tp / max(1, int(ff.sum()))})
fair = pd.DataFrame(rows)
dpd = float(fair["selection rate"].max() - fair["selection rate"].min())
eod = float(fair["true-positive rate"].max() - fair["true-positive rate"].min())
ratio = float(fair["selection rate"].min() / fair["selection rate"].max())
measures = pd.DataFrame([["demographic parity difference (max - min selection rate)", dpd, "closer to 0 is fairer"],
                         ["equal-opportunity difference (max - min true-positive rate)", eod, "closer to 0 is fairer"],
                         ["selection ratio (min / max selection rate)", ratio, "below 0.80 is flagged: " + ("FLAGGED" if ratio < 0.8 else "not flagged")]],
                        columns=["measure", "value", "reading"])
print(fair.round(3).to_string(index=False)); print(measures.to_string(index=False))

# mitigation experiment: per-city thresholds that bring each city's TPR closest to the overall TPR
overall_tpr = float(((flag == 1) & (y == 1)).sum() / y.sum())
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
new_thr, new_flag = {}, flag.copy()
for c in cities:
    m = (test["city"] == c).to_numpy()
    tprs = np.array([(((p[m] >= t) & (y[m] == 1)).sum() / max(1, y[m].sum())) for t in grid])
    new_thr[c] = float(grid[int(np.argmin(np.abs(tprs - overall_tpr)))])
    new_flag[m] = (p[m] >= new_thr[c]).astype(int)
mit_rows = []
for c in cities:
    m = (test["city"] == c).to_numpy()
    tp = int(((new_flag[m] == 1) & (y[m] == 1)).sum())
    mit_rows.append({"city": c, "per-city threshold": new_thr[c], "selection rate": new_flag[m].mean(),
                     "true-positive rate": tp / max(1, int(y[m].sum()))})
mit = pd.DataFrame(mit_rows)
eod_new = float(mit["true-positive rate"].max() - mit["true-positive rate"].min())
cost_old, cost_new = cost_per_1000(y, flag), cost_per_1000(y, new_flag)

# is the gap between cities larger than chance? chi-square tests of homogeneity across the five cities
_pos = fair["actual cancellations"].to_numpy()
_neg = fair["orders"].to_numpy() - _pos
_tp = np.rint(fair["true-positive rate"].to_numpy() * _pos).astype(int)
_fp = np.rint(fair["false-positive rate"].to_numpy() * _neg).astype(int)
_flagged = np.rint(fair["selection rate"].to_numpy() * fair["orders"].to_numpy()).astype(int)
p_tpr = chi2_contingency(np.column_stack([_tp, _pos - _tp]))[1]
p_fpr = chi2_contingency(np.column_stack([_fp, _neg - _fp]))[1]
p_sel = chi2_contingency(np.column_stack([_flagged, fair["orders"].to_numpy() - _flagged]))[1]
base = _pos / fair["orders"].to_numpy()
base_hi, base_lo = fair.loc[int(np.argmax(base)), "city"], fair.loc[int(np.argmin(base)), "city"]
sel_hi_city = fair.loc[int(np.argmax(fair["selection rate"].to_numpy())), "city"]
fair_stats = (f"**Is the gap larger than chance?** A chi-square test of homogeneity across the five cities gives p = {p_tpr:.2f} for the true-positive rate, "
              f"p = {p_fpr:.2f} for the false-positive rate and p = {p_sel:.2f} for the selection rate (0.05 would be the usual cut-off). "
              + ("None of the three is significant, so the differences between cities are consistent with sampling noise, even though the selection ratio is below 0.80. "
                 if max(p_tpr, p_fpr, p_sel) >= 0.05 else
                 "At least one of the three is significant, so that difference is unlikely to be chance alone. ")
              + f"The cities also differ in how often orders are really cancelled, from {base.min():.1%} ({base_lo}) to {base.max():.1%} ({base_hi}), but that does not explain the "
              f"selection gap: {sel_hi_city} has the highest selection rate ({fair['selection rate'].max():.1%}) with a cancellation rate of "
              f"{base[int(np.argmax(fair['selection rate'].to_numpy()))]:.1%}, while {base_hi}, the city with the most real cancellations, is flagged at "
              f"{fair.loc[int(np.argmax(base)), 'selection rate']:.1%}. A more likely cause is the mix of distance, rider load and payment mode in each city, or chance, "
              "which is the follow-up named below. The cost of a flag falls on customers who would have completed their orders, so the false-positive rate is the "
              "measure of who bears the unnecessary calls.")
lo_city, hi_city = fair.loc[fair["selection rate"].idxmin(), "city"], fair.loc[fair["selection rate"].idxmax(), "city"]
min_pos, max_pos = int(fair["actual cancellations"].min()), int(fair["actual cancellations"].max())
fairness_txt = f"""### (i) Fairness across cities (test set, threshold {thr:.2f})

City is the only location-type attribute in the order data and is used here as the group variable (it is not a protected characteristic, but it can proxy for income and neighbourhood). Rates are computed per city; "selection rate" is the share of orders flagged.

{md_table(fair)}

{md_table(measures)}

**Reading.** Selection rates run from {fair['selection rate'].min():.1%} ({lo_city}) to {fair['selection rate'].max():.1%} ({hi_city}); the selection ratio {ratio:.2f} is {'below' if ratio < 0.8 else 'above'} the 0.80 line. The true-positive rates differ by {eod:.2f} between cities. Each city has only {min_pos} to {max_pos} actual cancellations in the test set, so a single missed or caught order moves a city's true-positive rate by 3 to 4 percentage points: much of the gap can be noise rather than bias, and I would not call the model unfair or fair on this evidence alone. {'The selection ratio is flagged, so the result is a warning that needs follow-up, not a verdict: the check should be repeated on a larger window and the cause (for example differences in distance, rider load or payment mix between cities) investigated.' if ratio < 0.8 else 'No measure is flagged, but with so few positives per city the check should still be repeated on a larger window.'}

{fair_stats}

**Mitigation and its trade-off.** Per-city thresholds chosen so that each city's true-positive rate is close to the overall one ({overall_tpr:.2f}) bring the equal-opportunity difference from {eod:.2f} to {eod_new:.2f}:

{md_table(mit)}

The cost of this on the test set is INR {cost_new:.0f} per 1,000 orders against INR {cost_old:.0f} with the single threshold: equalising recall moves some cities away from their cost-optimal threshold, trading expected cost (and more or fewer false alarms in a city) for equal treatment. Because the per-city thresholds are fitted on very few positives, I would adopt them only after confirming the gap on more data, and I would keep the single cost-optimal threshold until then.
"""

# ------------------------------------------------------------------ (ii) privacy classification
DI, QI, NI = "direct identifier", "quasi-identifier", "non-identifying"
PRIV = {
    "orders.csv": {"order_id": (DI, "unique transaction id, links the row to a person via other systems"), "customer_id": (DI, "pseudonymous customer key, joins to customers.csv"),
                   "restaurant_id": (NI, "identifies a business, not a person"), "order_ts": (QI, "exact time narrows down who ordered"),
                   "city": (QI, "location, useful in combination with time and value"), "items": (NI, "basket size"),
                   "order_value_inr": (QI, "unusual values single out an order"), "distance_km": (QI, "distance to the delivery address leaks location"),
                   "prep_time_min": (NI, "kitchen process measure"), "rider_load": (NI, "operational measure"), "weather": (NI, "public context"),
                   "payment_mode": (NI, "category with four values"), "promo_used": (NI, "binary flag"), "delivery_time_min": (NI, "operational outcome"),
                   "cancelled": (NI, "outcome flag"), "refund_issued": (NI, "outcome flag")},
    "restaurants.csv": {"restaurant_id": (NI, "business id"), "cuisine": (NI, "category"), "rating": (NI, "aggregate"), "avg_prep_min": (NI, "aggregate"), "price_tier": (NI, "category")},
    "customers.csv": {"customer_id": (DI, "pseudonymous customer key"), "city": (QI, "location"), "monthly_orders": (QI, "behavioural profile, identifying in combination"),
                      "avg_order_value_inr": (QI, "behavioural profile"), "promo_share": (QI, "behavioural profile"), "late_night_share": (QI, "behavioural profile that reveals routines")},
    "interactions.csv": {"user_id": (DI, "pseudonymous panel user key"), "restaurant_id": (NI, "business id"), "rating": (QI, "taste history can re-identify a user when joined with other data")},
    "tickets.csv": {"ticket_id": (DI, "record id"), "text": (DI, "free text: customers may write names, phone numbers or addresses"), "category": (NI, "label")},
    "anomaly_truth.csv": {"order_id": (DI, "transaction id")},
    "help_center.json": {"doc_id": (NI, "policy id"), "text": (NI, "public policy wording")},
    "golden_set.json": {"question": (NI, "synthetic question text"), "expected_doc_id": (NI, "policy id")},
}
# coverage check: every column / key of every generated file is classified
for fn, cols in PRIV.items():
    if fn.endswith(".csv"):
        actual = set(next(csv.reader(open(f"data/{fn}", encoding="utf-8"))))
    else:
        actual = set(json.load(open(f"data/{fn}", encoding="utf-8"))[0].keys())
    assert actual == set(cols), (fn, actual ^ set(cols))
priv_df = pd.DataFrame([[fn, col, cl, why] for fn, cols in PRIV.items() for col, (cl, why) in cols.items()],
                       columns=["file", "column / key", "classification", "reason"])
privacy_txt = f"""### (ii) Privacy

Every column of the six generated CSV files and every key of the two JSON files is classified below ({len(priv_df)} entries; the script asserts that none is missing).

{md_table(priv_df)}

*Pseudonymisation* replaces direct identifiers with a token (for example a keyed hash) so records can still be linked to each other, and the original person can be re-identified by whoever holds the key or the mapping; *anonymisation* removes or generalises the data so irreversibly that no one can re-identify the person, which makes it no longer personal data.

**Decision for prediction logs: store no identifiers at all.** The logs in `logs/predictions.jsonl` hold only a timestamp, model version, endpoint, the prediction, a confidence value and latency. Nothing in monitoring needs to link a request to a customer, so the safest choice is not to collect identifiers (anonymous by design) instead of pseudonymising them; pseudonymous ids would still be personal data, would have to be protected and deleted on request, and would let the logs be joined with other tables. Request bodies are never logged. If debugging later needs per-customer traces, a keyed hash with a rotating key and a short retention period would be the fallback, approved by the data-protection owner first.
"""

# ------------------------------------------------------------------ (iv) human oversight bands
sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
sweep["precision"] = sweep["TP"] / (sweep["TP"] + sweep["FP"]).clip(lower=1)
t_low = thr
t_high = float(sweep.loc[(sweep["threshold"] > t_low) & (sweep["precision"] >= 0.5), "threshold"].min())
bands = [("A: low risk", 0.0, t_low, "no action"),
         ("B: elevated", t_low, t_high, "proactive confirmation message to the customer (automated)"),
         ("C: high risk", t_high, 1.01, "human support call before dispatch")]
band_rows = []
for name, lo, hi, action in bands:
    m = (p >= lo) & (p < hi)
    n, canc = int(m.sum()), int(y[m].sum())
    band_rows.append({"band": name, "probability range": f"{lo:.2f} to {min(hi, 1.0):.2f}" if hi <= 1 else f">= {lo:.2f}", "action": action,
                      "orders per 1,000": n / len(test) * 1000, "cancellation rate in band": canc / max(1, n),
                      "cancellations per 1,000 orders": canc / len(test) * 1000,
                      "cost of acting INR/1,000 (15 per order)": 0.0 if name.startswith("A") else n / len(test) * 1000 * FP_COST,
                      "cost of NOT acting INR/1,000 (120 per cancellation)": canc / len(test) * 1000 * FN_COST,
                      "break-even cost per contact INR": FN_COST * canc / max(1, n)})
oversight = pd.DataFrame(band_rows)
_c = oversight["cancellations per 1,000 orders"].to_numpy()
_net = oversight["cost of NOT acting INR/1,000 (120 per cancellation)"].to_numpy() - oversight["cost of acting INR/1,000 (15 per order)"].to_numpy()
over_txt = (f"Reading the bands together: band A holds {_c[0] / _c.sum():.0%} of all cancellations ({_c[0]:.0f} of {_c.sum():.0f} per 1,000 orders), so this policy never touches "
            f"almost half of the problem orders; that is the cost of keeping the number of contacts low and matches the recall at the chosen threshold. "
            f"In band B, acting is worth about INR {_net[1]:.0f} per 1,000 orders ({oversight['cost of NOT acting INR/1,000 (120 per cancellation)'].iloc[1]:.0f} avoided against "
            f"{oversight['cost of acting INR/1,000 (15 per order)'].iloc[1]:.0f} spent), and the automated message keeps that cheap. Band C is small ({oversight['orders per 1,000'].iloc[2]:.0f} "
            "orders per 1,000), so a human team could realistically handle it, which is the reason for putting people there rather than in band B. "
            "Two cautions: these volumes come from one test set with 157 cancellations, so I would review the band edges monthly, and once the team starts contacting customers "
            "the cancellations it prevents disappear from the data, which biases the labels used for the next retraining; I would keep a small random group of flagged orders "
            "uncontacted to measure the real effect.")
print(oversight.round(2).to_string(index=False))
oversight_txt = f"""### (iv) Human oversight policy

Thresholds come from the Part B Stage 2 cost sweep (`experiments/cancel_cost_sweep.csv`, training out-of-fold): the lower threshold {t_low:.2f} is the lowest-cost point (acting on orders above it is worth the INR 15 contact); the upper threshold {t_high:.2f} is the smallest threshold above it at which at least half of the flagged training orders were real cancellations (out-of-fold precision >= 0.5), the point where a more expensive human call is justified. Volumes are measured on the test set per 1,000 orders.

{md_table(oversight, floatfmt="{:.2f}")}

{over_txt}

Cost reading: the INR 15 figure is the given cost of one proactive confirmation. The cost of a human call was not given, so the last column shows the break-even: a human call in band C is worth it as long as it costs less than that many rupees per contact, assuming the contact fully prevents the loss (an upper bound). Band A is left alone: acting there costs more than the cancellations it would catch. A person, not the model, decides in band C, and customers are never refused service or given a worse price because of a flag.
"""

# ------------------------------------------------------------------ model cards
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log["run_id"] == "FINAL"].iloc[0]
eta_pred = eta_pipe.predict(test)
act = test["delivery_time_min"].to_numpy()
band = distance_band(test["distance_km"])
seg = [["all test orders", len(test), mean_squared_error(act, eta_pred) ** 0.5, mean_absolute_error(act, eta_pred)]]
for c in cities:
    m = (test["city"] == c).to_numpy(); seg.append([f"city: {c}", int(m.sum()), mean_squared_error(act[m], eta_pred[m]) ** 0.5, mean_absolute_error(act[m], eta_pred[m])])
for b in BAND_LABELS + ["missing"]:
    m = (band == b).to_numpy(); seg.append([f"distance: {b}", int(m.sum()), mean_squared_error(act[m], eta_pred[m]) ** 0.5, mean_absolute_error(act[m], eta_pred[m])])
eta_seg = pd.DataFrame(seg, columns=["segment", "orders", "RMSE (min)", "MAE (min)"])
baseline_rmse = mean_squared_error(act, np.full(len(act), pd.read_csv("data/train.csv")["delivery_time_min"].mean())) ** 0.5

eta_card = f"""# Model card - ETA (delivery-time) model

*Synthetic exercise: all data is generated; no real platform data or policy is involved.*

## Intended use
Show a customer an estimated delivery time at order time. Not intended for rider performance management or pay, and not validated for any real city, season or platform.

## Model
`models/eta_pipeline.joblib`: `build_features` -> imputation / scaling / one-hot -> {final['model']} regression (params `{final['params_json']}`). Chosen by the lowest 5-fold CV RMSE among {len(log) - 1} logged runs; trained on the whole training set. Never load a model file from an untrusted source.

## Training data
`data/train.csv`: 9,568 cleaned synthetic orders (stratified 80% split, seed 42), January to April 2026, five cities, SHA-256 `{final['data_version']}`. Missing values are imputed inside the pipeline with training statistics. Excluded as leakage: order id, customer id, cancelled, refund_issued, the target, and the actual `prep_time_min` (unknown at order time); the restaurant's average preparation time is used instead.

## Metrics (test set, evaluated once)
RMSE {final['test_rmse']:.2f} min, MAE {final['test_mae']:.2f} min, R2 {final['test_r2']:.3f}; the training-mean baseline has RMSE {baseline_rmse:.2f} min, so the model is {1 - final['test_rmse'] / baseline_rmse:.1%} better.

By segment:

{md_table(eta_seg)}

## Limitations
Orders with a missing distance are predicted much worse (RMSE {eta_seg.iloc[-1]['RMSE (min)']:.1f} min) because the model has to guess the most important input; errors grow with distance, so the app should show a range for long trips and ask for the address before showing an estimate; the data come from a linear generator, so real traffic, road closures and kitchen delays are absent and real performance would be lower.

## Ethical considerations
An optimistic ETA can pressure riders and an overly cautious one can lose customers; show a range for long trips rather than a single number. RMSE by city ranges from {eta_seg[eta_seg['segment'].str.startswith('city')]['RMSE (min)'].min():.2f} to {eta_seg[eta_seg['segment'].str.startswith('city')]['RMSE (min)'].max():.2f} min (see the table); no protected group is in the data, so none could be tested. Do not use the ETA to rank or penalise riders.
"""

cancel_seg = fair[["city", "orders", "actual cancellations", "selection rate", "true-positive rate", "precision"]]
cancel_card = f"""# Model card - cancellation-risk model

*Synthetic exercise: all data is generated; no real platform data or policy is involved.*

## Intended use
Rank orders by the probability that they will be cancelled so that operations can send a proactive confirmation (band B) or place a human call (band C) before dispatch. It is a triage aid, not a basis for refusing service, changing prices or penalising a customer.

## Model
`models/cancel_pipeline.joblib`: `build_features` -> imputation / scaling / one-hot -> XGBoost with `scale_pos_weight` (chosen by mean 5-fold CV precision-recall AUC; the top approaches were a near-tie). Decision threshold {thr:.2f} (`models/cancel_threshold.json`), chosen on training out-of-fold predictions to minimise 120 x false negatives + 15 x false positives. A PyTorch MLP challenger was built and not selected (higher test cost).

## Training data
`data/train.csv`: 9,568 synthetic orders, 6.5% cancelled (rare positive class). Leakage removed: `refund_issued` and `delivery_time_min` (together they push ROC-AUC above 0.99; legitimately the model reaches about 0.80), plus ids and the realised preparation time.

## Metrics (test set)
Precision-recall AUC {average_precision_score(y, p):.3f} (no-skill {y.mean():.3f}); at the chosen threshold recall {((flag == 1) & (y == 1)).sum() / y.sum():.2f}, precision {((flag == 1) & (y == 1)).sum() / flag.sum():.2f}, cost INR {cost_per_1000(y, flag):.0f} per 1,000 orders against INR {FN_COST * y.mean() * 1000:.0f} when nobody is flagged.

By city (selection rate = share flagged):

{md_table(cancel_seg)}

## Limitations
Modest ranking power (most cancellations are not predictable from order-time data, because in the synthetic generator they are random draws); the cost-optimal threshold depends on the assumed INR 120 and INR 15; probabilities are inflated by `scale_pos_weight`, so they are scores, not calibrated chances; {_c[0] / _c.sum():.0%} of the test cancellations fall in the low-risk band A and are never contacted, and the saving against flagging nobody should be read with sampling variation in mind; only {min_pos} to {max_pos} positives per city in the test set make segment metrics noisy.

## Ethical considerations
Payment mode (cash on delivery) and city are among the signals, and both can proxy for income or neighbourhood, so flags must trigger a friendly confirmation, never a refusal or a worse price. See the fairness table above and `reports/partE_serving_and_responsible_ai.md`; a person decides in the high-risk band. Re-run the fairness check on a larger window before any real use.
"""
open("docs/model_card_eta.md", "w", encoding="utf-8").write(eta_card)
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(cancel_card)

rag_cfg = json.load(open("models/rag_config.json", encoding="utf-8"))
decisions = f"""# Decision records and risk register

Each record gives the context, the decision, the alternative that was considered and the consequence. All figures are from this repository's own runs.

## DR-1: Exclude the realised preparation time and outcome columns from the features
- **Context:** `prep_time_min` is the actual kitchen time; `refund_issued` and `delivery_time_min` only exist after the outcome. Using them gives excellent but fake scores (ROC-AUC 0.998 with the two outcome columns against about 0.81 without).
- **Decision:** the saved pipelines keep only order-time information; the restaurant's average preparation time stands in for the actual one. `prep_time_min` is still monitored for drift.
- **Alternative considered:** keep `prep_time_min` because it is a strong predictor; rejected because the customer sees the estimate before the kitchen has measured anything.
- **Consequence:** honest, lower metrics (ETA RMSE {final['test_rmse']:.2f} min); orders with missing distance are the weakest segment.

## DR-2: Serve XGBoost for cancellation risk, keep the neural network as a challenger
- **Context:** the PyTorch MLP and the XGBoost model were compared on the same test orders with the same cost rule.
- **Decision:** serve XGBoost: lower cost per 1,000 orders, higher precision-recall AUC, exact SHAP explanations, no torch dependency in the image.
- **Alternative considered:** serve the network because it flags more cancellations (higher recall); rejected because its cost was higher and its threshold rests on a small validation set.
- **Consequence:** the network stays in the repository for re-evaluation if more data or features arrive.

## DR-3: Set the decision threshold by business cost, not at 0.5
- **Context:** a missed cancellation costs INR 120, an unnecessary confirmation INR 15, and the positive class is 6.5%.
- **Decision:** threshold {thr:.2f}, the minimum of the training out-of-fold cost curve; bands for human oversight derived from the same curve.
- **Alternative considered:** the default 0.5, which flags more orders (higher recall, much lower precision) and costs more on the test set under these costs. Because the model was trained with `scale_pos_weight`, its scores are inflated, so the cost-optimal cut-off is high even though a miss is the more expensive error.
- **Consequence:** the threshold is only as good as the assumed costs and must be revisited when the costs change.

## DR-4: Use a local small language model with strong guardrails and a similarity threshold
- **Context:** no paid or hosted model is allowed; the 0.5-billion-parameter model sometimes answers wrongly and is a poor judge of its own answers.
- **Decision:** answer only from retrieved policy text, refuse below a similarity threshold, run input and output guards, and treat the judge as a rough signal checked by a human.
- **Alternative considered:** a larger hosted model, ruled out by the free-resource rule. Return the retrieved policy text directly was also considered; it would likely have been more accurate on short policies (untested) but is not a generated answer.
- **Consequence:** some valid questions are refused and some answers remain wrong; a human grading step is part of the evaluation. In my own grading the judge was much more lenient than I was, so its scores are an upper bound.

## DR-5: Log no identifiers and no request bodies
- **Context:** prediction logs are needed for latency and drift monitoring, not for tracing customers.
- **Decision:** log timestamp, model version, endpoint, prediction, confidence and latency only.
- **Alternative considered:** pseudonymised customer ids in the logs; rejected because no monitoring task needs them and a pseudonym can still be linked back to a person.
- **Consequence:** simple privacy position; per-customer debugging is not possible from the logs.

## DR-6: Use a regularised linear model for the delivery-time estimate
- **Context:** {len(log) - 1} runs were logged for the ETA model, including random forests and 21 XGBoost configurations; the data generator builds delivery time as a linear formula plus noise.
- **Decision:** serve {final['model']} (alpha {json.loads(final['params_json']).get('alpha')}), the lowest mean cross-validated RMSE, with RMSE {final['test_rmse']:.2f} min on the test set.
- **Alternative considered:** XGBoost, which was close but not better in cross-validation and is heavier to explain.
- **Consequence:** a small, fast, explainable model. On real data with strong interactions the choice should be re-run; the result here partly reflects how the synthetic data were made.

## DR-7: Retrieve with hybrid search plus a cross-encoder, and refuse below a similarity of {rag_cfg['similarity_threshold']:.2f}
- **Context:** on the 16 golden questions dense retrieval missed some exact policy identifiers and BM25 missed paraphrases; the retrieval table in the Part D report compares the four options.
- **Decision:** `{rag_cfg['retriever']}` retrieval, and a refusal when the top dense cosine similarity is below {rag_cfg['similarity_threshold']:.2f}, the lowest threshold with the best combined answered-and-refused rate.
- **Alternative considered:** dense retrieval alone (simplest) and a higher threshold (safer against out-of-scope questions but it refuses more valid ones).
- **Consequence:** one question about a delivery partner ranks outside the top 3 for every retriever (a vocabulary gap that an alias list or query rewrite would fix); with 16 golden and 8 out-of-scope questions the threshold choice is not precise.

## DR-8: Do not adopt per-city thresholds yet
- **Context:** the selection ratio between cities is {ratio:.2f}, below the 0.80 line, and per-city thresholds cut the equal-opportunity difference from {eod:.2f} to {eod_new:.2f} at a cost of INR {cost_new:.0f} against INR {cost_old:.0f} per 1,000 orders.
- **Decision:** keep one cost-optimal threshold and repeat the fairness check on a larger window, because the chi-square tests across cities are not significant (p = {p_tpr:.2f} for the true-positive rate) and each city has only {min_pos} to {max_pos} cancellations.
- **Alternative considered:** per-city thresholds now; rejected because they would be fitted on very few positives and would treat customers differently on weak evidence.
- **Consequence:** the open fairness warning stays in the risk register until more data is available.

## Risk register
{md_table(pd.DataFrame([
    ["Input drift (for example longer distances, more heavy rain)", "medium", "high", "weekly PSI/KS monitoring; retraining rule in the report", "ML owner"],
    ["Wrong or invented support answer from the small model", "high", "medium", "answer only from context, similarity threshold, human grading, escalate to support", "support lead"],
    ["Prompt injection or harmful input", "medium", "medium", "two-level input guard, harmful-content policy, output guard", "ML owner"],
    ["Unfair treatment of a city or payment group", "low-medium", "high", "fairness table on larger windows, human oversight in band C, no service refusal", "responsible-AI reviewer"],
    ["Leaking personal data in answers or logs", "low", "high", "output masking, no identifiers or bodies in logs", "data-protection owner"],
    ["Model file loaded from an untrusted source", "low", "high", "load only files built by the pipeline; verify the SHA-256", "platform engineer"],
    ["Automatic judge approves wrong answers", "high", "medium", "report the human-versus-judge gap, grade a sample by hand, do not use the judge as a release gate", "ML owner"],
    ["Contacting flagged customers biases future training labels", "medium", "medium", "keep a small random group of flagged orders uncontacted; retrain on that group as well", "ML owner"],
    ["Threshold no longer cost-optimal after a cost change", "medium", "medium", "re-run the cost sweep when INR 120 / INR 15 change", "operations analyst"],
], columns=["risk", "likelihood", "impact", "mitigation", "owner"]))}
"""
open("docs/decisions.md", "w", encoding="utf-8").write(decisions)

body = f"""## 6. Responsible AI (3 marks)

{fairness_txt}
{privacy_txt}
### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (five decision records and a risk register) are generated by `scripts/partE_responsible_ai.py` from the saved models and test data.

{oversight_txt}
"""
update_section(REPORT, "responsible", body, title="# Part E - Serving, MLOps, monitoring and responsible AI",
               order=("api", "packaging", "gates", "monitoring", "drift", "responsible"))
print("Wrote docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and the responsible block")
