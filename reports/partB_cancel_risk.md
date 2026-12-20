# Part B, Stage 2 - Cancellation-risk classifier

All numbers come from `scripts/partB_cancel.py`. Model choice uses stratified 5-fold CV on the training set (shuffle, seed 42, the same folds for every approach); the decision threshold is chosen on training out-of-fold probabilities; test figures are reported only after those choices.

## 1. Framing and imbalance diagnostics

Positive class = `cancelled == 1` (the order falls apart before delivery). Business costs: a missed cancellation (false negative) costs INR 120, an unnecessary proactive confirmation (false positive) costs INR 15.

| set | not cancelled (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

| measure | value |
|---|---|
| accuracy of a 'never cancelled' dummy (test) | 0.9344 |
| precision-recall AUC of a no-skill classifier (= positive rate, test) | 0.0656 |

Accuracy is misleading here because a model that never flags anything already scores about 93% while catching no cancellation at all; ROC-AUC is flattering because the false-positive rate is divided by the huge number of negatives, so many false alarms barely move it. Precision-recall AUC ignores true negatives and directly measures how well the few real cancellations are ranked and how many alarms are false, so it is the headline metric.

## 2. Leakage audit with evidence

| model (test ROC-AUC, reporting figure) | ROC-AUC |
|---|---|
| logistic regression WITH refund_issued and delivery_time_min | 0.9976 |
| logistic regression, leak-free feature set | 0.8061 |

The first number is not skill. `refund_issued` is recorded after the outcome and equals 1 for every cancelled order, and `delivery_time_min` only exists once a delivery has happened, so neither is known when the order is placed and the cancellation decision has to be made. Removing them drops the test ROC-AUC from 0.998 to 0.806, so the honest ability to rank orders at order time is far lower than the leaked model suggests; a score near 1.0 on a rare event should be treated as a warning sign, not a result. Both are removed and everything below uses the leak-free feature set.

### Leakage register additions for this stage

| column | decision | reason |
|---|---|---|
| cancelled | target | the quantity being predicted |
| refund_issued | excluded | recorded after the outcome; 1 for every cancelled order (direct leakage) |
| delivery_time_min | excluded | realised only after delivery; unknown at order time |
| order_id, customer_id, is_value_outlier | excluded | identifiers / bookkeeping flag (same as the ETA stage) |
| prep_time_min | excluded | actual kitchen time is not known at order time; the restaurant average (`avg_prep_min`) is available and used (same decision as the ETA stage) |
| rider_load | kept | dispatch state at order time (same decision as the ETA stage; if no rider is matched yet, serving uses the zone's current average) |

## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)

Precision, recall and F1 were also computed by hand from the confusion-matrix cells (TP/(TP+FP), TP/(TP+FN), 2PR/(P+R)) and asserted equal to the library values.

**Logistic regression, default**

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2229 | 6 |
| actual 1 | 144 | 13 |

| metric | by hand from cells | library |
|---|---|---|
| precision | 0.6842 | 0.6842 |
| recall | 0.0828 | 0.0828 |
| F1 | 0.1477 | 0.1477 |

**Logistic regression, class_weight='balanced'**

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1654 | 581 |
| actual 1 | 44 | 113 |

| metric | by hand from cells | library |
|---|---|---|
| precision | 0.1628 | 0.1628 |
| recall | 0.7197 | 0.7197 |
| F1 | 0.2656 | 0.2656 |

The default model looks careful, with precision 0.68, but its recall is only 0.08: it finds 13 of the 157 real cancellations in the test set and misses the rest, because with so few positives the 0.5 cut-off is almost never reached. Class weights flip the trade-off (recall 0.72, precision 0.16, 581 false alarms). Neither is the right operating point; the right one depends on the cost of each mistake, which is why the threshold is tuned on cost in section 6.

Class prediction versus predicted probability for five test orders (default model): the class is just the probability cut at 0.5, so it throws away how close an order was to the line.

| order_id | actual | predicted probability | predicted class (0.5) |
|---|---|---|---|
| 100376.0000 | 0.0000 | 0.0212 | 0.0000 |
| 105045.0000 | 0.0000 | 0.2209 | 0.0000 |
| 105272.0000 | 0.0000 | 0.0099 | 0.0000 |
| 104708.0000 | 0.0000 | 0.0075 | 0.0000 |
| 101619.0000 | 1.0000 | 0.5291 | 1.0000 |

## 4. Resampling inside the validation loop: five approaches

Stratified 5-fold CV on the training set (`shuffle=True, random_state=42`, identical folds for all five). Precision, recall and F1 use the 0.5 threshold. Approach (c) is an `imblearn.pipeline.Pipeline` `[build_features -> preprocessing -> SMOTE -> LogisticRegression]`: the sampler is applied only when the pipeline is fitted, so inside each CV fold SMOTE sees the training part only and the validation fold (and the test set) is never oversampled. XGBoost uses `scale_pos_weight` = 14.28 (negatives / positives of the training labels).

| approach | precision | recall | F1 | PR-AUC | PR-AUC fold SD | ROC-AUC |
|---|---|---|---|---|---|---|
| (a) LogReg default | 0.5206 | 0.0511 | 0.0926 | 0.2608 | 0.0348 | 0.7781 |
| (b) LogReg class weights | 0.1505 | 0.6806 | 0.2464 | 0.2501 | 0.0311 | 0.7755 |
| (c) LogReg + SMOTE (train folds only) | 0.1520 | 0.6774 | 0.2482 | 0.2510 | 0.0321 | 0.7737 |
| (d) RandomForest class weights | 0.4082 | 0.1614 | 0.2303 | 0.2485 | 0.0334 | 0.7691 |
| (e) XGBoost scale_pos_weight | 0.1718 | 0.6358 | 0.2704 | 0.2705 | 0.0232 | 0.7818 |

Best by mean CV precision-recall AUC: **(e) XGBoost scale_pos_weight** (0.2705); the runner-up is (a) LogReg default (0.2608). The gap (0.0097) is smaller than one fold standard deviation (0.0232), so this is a near-tie and the choice is not clear-cut; I still pick by the stated criterion.

The main lesson from the table is that class weights and SMOTE did not improve the ranking quality: their PR-AUC (0.250 and 0.251) is no better than the default logistic regression (0.261). They mostly move the operating point, trading precision for recall, and a threshold chosen on cost does that more directly. XGBoost is chosen because it has the highest mean PR-AUC and the smallest fold-to-fold spread, not because it wins by a wide margin.

## 5. Interpretable tree and pruning

| tree | depth | train PR-AUC | test PR-AUC (reporting) | train-test gap |
|---|---|---|---|---|
| unpruned (no depth limit) | 24 | 1.0000 | 0.0846 | 0.9154 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 0.2072 | 0.2112 | -0.0040 |

The unpruned tree memorises the training data (train PR-AUC 1.000) and falls to 0.085 on test; pruning (depth and leaf size chosen by 5-fold CV PR-AUC from depth 3-4 and leaf size 20/50/100) shrinks the train-test gap from 0.915 to -0.004. A tree with no depth limit memorises individual training orders, so its training score says nothing about new orders. The pruned tree is readable, but its test PR-AUC (0.211) is well below the chosen model's figure in section 6, so it is useful for explanation, not for serving.

Root node Gini impurity by hand, 1 - sum(p^2) with p(cancelled) = 0.0654: 0.1222916096; library `tree_.impurity[0]`: 0.1222916096; equal to within 1e-9 (asserted).

Pruned tree rules (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_sin <= -0.51
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_sin >  -0.51
|   |   |   |   |--- class: 0
```

## 6. Threshold tuning by business cost

Out-of-fold predicted probabilities on the training set from the chosen approach, thresholds 0.05 to 0.95 in steps of 0.01 (91 values), cost = (120 x FN + 15 x FP) / orders x 1,000. The full sweep is in `experiments/cancel_cost_sweep.csv`; every fifth value and the minimum are shown:

| threshold | FP | FN | TP | flagged | cost_inr_per_1000 |
|---|---|---|---|---|---|
| 0.05 | 8669.00 | 2.00 | 624.00 | 9293.00 | 13615.70 |
| 0.10 | 7798.00 | 17.00 | 609.00 | 8407.00 | 12438.34 |
| 0.15 | 6772.00 | 33.00 | 593.00 | 7365.00 | 11030.52 |
| 0.20 | 5806.00 | 53.00 | 573.00 | 6379.00 | 9766.93 |
| 0.25 | 4899.00 | 74.00 | 552.00 | 5451.00 | 8608.38 |
| 0.30 | 4122.00 | 97.00 | 529.00 | 4651.00 | 7678.72 |
| 0.35 | 3469.00 | 130.00 | 496.00 | 3965.00 | 7068.88 |
| 0.40 | 2884.00 | 161.00 | 465.00 | 3349.00 | 6540.55 |
| 0.45 | 2370.00 | 188.00 | 438.00 | 2808.00 | 6073.37 |
| 0.50 | 1917.00 | 228.00 | 398.00 | 2315.00 | 5864.86 |
| 0.55 | 1533.00 | 265.00 | 361.00 | 1894.00 | 5726.90 |
| 0.60 | 1171.00 | 307.00 | 319.00 | 1490.00 | 5686.14 |
| 0.63 | 992.00 | 328.00 | 298.00 | 1290.00 | 5668.90 |
| 0.65 | 876.00 | 351.00 | 275.00 | 1151.00 | 5775.50 |
| 0.70 | 615.00 | 393.00 | 233.00 | 848.00 | 5893.08 |
| 0.75 | 380.00 | 447.00 | 179.00 | 559.00 | 6201.92 |
| 0.80 | 206.00 | 487.00 | 139.00 | 345.00 | 6430.81 |
| 0.85 | 84.00 | 558.00 | 68.00 | 152.00 | 7130.02 |
| 0.90 | 18.00 | 595.00 | 31.00 | 49.00 | 7490.59 |
| 0.95 | 0.00 | 622.00 | 4.00 | 4.00 | 7801.00 |

Lowest training out-of-fold cost: threshold **0.63** (5668.9 INR per 1,000 orders; for context, flagging nobody costs 7851.2 and flagging everybody 14018.6 on the training labels). That fixed threshold is saved in `models/cancel_threshold.json` and applied once to the test set:

| threshold | TN | FP | FN | TP | precision | recall | cost INR / 1,000 orders |
|---|---|---|---|---|---|---|---|
| chosen threshold 0.63 | 1977 | 258 | 72 | 85 | 0.2478 | 0.5414 | 5229.9331 |
| default 0.50 | 1741 | 494 | 51 | 106 | 0.1767 | 0.6752 | 5656.3545 |

Test precision-recall AUC of the final model: 0.3289 (no-skill 0.0656). Test reference costs per 1,000 orders: flag nobody 7876.3, flag everybody 14015.5.

At the chosen threshold the test cost is 5230 against 5656 at 0.5 and 7876 for doing nothing, a saving of 34% on the do-nothing policy. A missed cancellation costs 8 times a wasted call, so for well-calibrated probabilities the best cut-off would be low (about 0.11). The chosen model was trained with `scale_pos_weight` = 14.3, which multiplies the odds of a cancellation by roughly that factor (so its scores are inflated), so the cost-optimal cut-off lands near 0.63 on its own scale (a calibrated 0.11 corresponds to about 0.64 after that weighting). The saving is real but modest: even the best model catches about half of the cancellations, and the test cost is lower than the training estimate, which I read as sampling variation (only 157 test positives) and not as proof the model improved.

## 7. Explanation with SHAP

SHAP `TreeExplainer` on the XGBoost model (the chosen model), explaining the test orders. Values are in log-odds (the raw margin), not probability.

Global importance, the five features with the largest mean absolute SHAP value:

| feature | mean |SHAP| |
|---|---|
| num__rider_load | 0.4775 |
| cat__payment_mode_cod | 0.4132 |
| num__order_value_inr | 0.4091 |
| num__distance_km | 0.3961 |
| num__promo_used | 0.2271 |

Three test orders, top three contributions each. Additivity `base + sum(SHAP) == predict(output_margin=True)` was asserted to within 1e-4 for each:

| order | order_id | base value (log-odds) | feature | value | sign | SHAP (log-odds) | base + sum(SHAP) | model raw margin |
|---|---|---|---|---|---|---|---|---|
| highest predicted risk | 107570 | 0.0866 | num__distance_km | distance_km = 10.66 | + | 0.7422 | 2.8944 | 2.8944 |
| highest predicted risk | 107570 | 0.0866 | cat__weather_heavy_rain | weather = heavy_rain | + | 0.6558 | 2.8944 | 2.8944 |
| highest predicted risk | 107570 | 0.0866 | cat__payment_mode_cod | payment_mode = cod | + | 0.5509 | 2.8944 | 2.8944 |
| near the median | 100373 | 0.0866 | cat__weather_heavy_rain | weather = heavy_rain | + | 0.7113 | -0.9010 | -0.9010 |
| near the median | 100373 | 0.0866 | num__rider_load | rider_load = 1.00 | - | -0.6475 | -0.9010 | -0.9010 |
| near the median | 100373 | 0.0866 | num__promo_used | promo_used = 1.00 | - | -0.4358 | -0.9010 | -0.9010 |
| lowest predicted risk | 100533 | 0.0866 | num__order_value_inr | order_value_inr = 124.00 | - | -1.3565 | -4.0256 | -4.0256 |
| lowest predicted risk | 100533 | 0.0866 | num__rider_load | rider_load = 0.00 | - | -0.9598 | -4.0256 | -4.0256 |
| lowest predicted risk | 100533 | 0.0866 | num__rest_rating | rest_rating = 5.00 | - | -0.6450 | -4.0256 | -4.0256 |

In plain language:

- Order 107570 (highest predicted risk, risk 94.8%): the model's score is driven mainly by distance_km = 10.66 (raises risk), weather = heavy_rain (raises risk), payment_mode = cod (raises risk).
- Order 100373 (near the median, risk 28.9%): the model's score is driven mainly by weather = heavy_rain (raises risk), rider_load = 1.00 (lowers risk), promo_used = 1.00 (lowers risk).
- Order 100533 (lowest predicted risk, risk 1.8%): the model's score is driven mainly by order_value_inr = 124.00 (lowers risk), rider_load = 0.00 (lowers risk), rest_rating = 5.00 (lowers risk).

The global ranking (num__rider_load, cat__payment_mode_cod, num__order_value_inr, ...) shows the model leans on rider load, cash payment, basket value and distance. These are the kinds of order-time signals an operations team can act on, but SHAP describes what the model uses, not what causes a cancellation. Each sentence above covers only the top three contributions of one order, so it is an explanation of that score, not a rule.

## 8. Artefacts

| file | details |
|---|---|
| models/cancel_pipeline.joblib | 0.05 MB; SHA-256 `f61216476a13345fa3073ab67e7db7ff4c0e3e1d30e69f31db40943cbba61f9b`; first step `build_features`; model = (e) XGBoost scale_pos_weight |
| models/cancel_threshold.json | threshold 0.63, chosen on training out-of-fold probabilities |

Never load a model file from an untrusted source: unpickling can execute arbitrary code.

