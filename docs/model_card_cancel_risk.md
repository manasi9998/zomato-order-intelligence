# Model card - cancellation-risk model

*Synthetic exercise: all data is generated; no real platform data or policy is involved.*

## Intended use
Rank orders by the probability that they will be cancelled so that operations can send a proactive confirmation (band B) or place a human call (band C) before dispatch. It is a triage aid, not a basis for refusing service, changing prices or penalising a customer.

## Model
`models/cancel_pipeline.joblib`: `build_features` -> imputation / scaling / one-hot -> XGBoost with `scale_pos_weight` (chosen by mean 5-fold CV precision-recall AUC; the top approaches were a near-tie). Decision threshold 0.63 (`models/cancel_threshold.json`), chosen on training out-of-fold predictions to minimise 120 x false negatives + 15 x false positives. A PyTorch MLP challenger was built and not selected (higher test cost).

## Training data
`data/train.csv`: 9,568 synthetic orders, 6.5% cancelled (rare positive class). Leakage removed: `refund_issued` and `delivery_time_min` (together they push ROC-AUC above 0.99; legitimately the model reaches about 0.80), plus ids and the realised preparation time.

## Metrics (test set)
Precision-recall AUC 0.329 (no-skill 0.066); at the chosen threshold recall 0.54, precision 0.25, cost INR 5230 per 1,000 orders against INR 7876 when nobody is flagged.

By city (selection rate = share flagged):

| city | orders | actual cancellations | selection rate | true-positive rate | precision |
|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1486 | 0.4545 | 0.1948 |
| Delhi | 450 | 25 | 0.1156 | 0.5600 | 0.2692 |
| Hyderabad | 426 | 29 | 0.1432 | 0.6207 | 0.2951 |
| Mumbai | 525 | 29 | 0.1657 | 0.6552 | 0.2184 |
| Pune | 473 | 41 | 0.1395 | 0.4634 | 0.2879 |

## Limitations
Modest ranking power (most cancellations are not predictable from order-time data, because in the synthetic generator they are random draws); the cost-optimal threshold depends on the assumed INR 120 and INR 15; probabilities are inflated by `scale_pos_weight`, so they are scores, not calibrated chances; 46% of the test cancellations fall in the low-risk band A and are never contacted, and the saving against flagging nobody should be read with sampling variation in mind; only 25 to 41 positives per city in the test set make segment metrics noisy.

## Ethical considerations
Payment mode (cash on delivery) and city are among the signals, and both can proxy for income or neighbourhood, so flags must trigger a friendly confirmation, never a refusal or a worse price. See the fairness table above and `reports/partE_serving_and_responsible_ai.md`; a person decides in the high-risk band. Re-run the fairness check on a larger window before any real use.
