# Decision records and risk register

Each record gives the context, the decision, the alternative that was considered and the consequence. All figures are from this repository's own runs.

## DR-1: Exclude the realised preparation time and outcome columns from the features
- **Context:** `prep_time_min` is the actual kitchen time; `refund_issued` and `delivery_time_min` only exist after the outcome. Using them gives excellent but fake scores (ROC-AUC 0.998 with the two outcome columns against about 0.81 without).
- **Decision:** the saved pipelines keep only order-time information; the restaurant's average preparation time stands in for the actual one. `prep_time_min` is still monitored for drift.
- **Alternative considered:** keep `prep_time_min` because it is a strong predictor; rejected because the customer sees the estimate before the kitchen has measured anything.
- **Consequence:** honest, lower metrics (ETA RMSE 5.57 min); orders with missing distance are the weakest segment.

## DR-2: Serve XGBoost for cancellation risk, keep the neural network as a challenger
- **Context:** the PyTorch MLP and the XGBoost model were compared on the same test orders with the same cost rule.
- **Decision:** serve XGBoost: lower cost per 1,000 orders, higher precision-recall AUC, exact SHAP explanations, no torch dependency in the image.
- **Alternative considered:** serve the network because it flags more cancellations (higher recall); rejected because its cost was higher and its threshold rests on a small validation set.
- **Consequence:** the network stays in the repository for re-evaluation if more data or features arrive.

## DR-3: Set the decision threshold by business cost, not at 0.5
- **Context:** a missed cancellation costs INR 120, an unnecessary confirmation INR 15, and the positive class is 6.5%.
- **Decision:** threshold 0.63, the minimum of the training out-of-fold cost curve; bands for human oversight derived from the same curve.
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
- **Context:** 36 runs were logged for the ETA model, including random forests and 21 XGBoost configurations; the data generator builds delivery time as a linear formula plus noise.
- **Decision:** serve Lasso (alpha 0.01), the lowest mean cross-validated RMSE, with RMSE 5.57 min on the test set.
- **Alternative considered:** XGBoost, which was close but not better in cross-validation and is heavier to explain.
- **Consequence:** a small, fast, explainable model. On real data with strong interactions the choice should be re-run; the result here partly reflects how the synthetic data were made.

## DR-7: Retrieve with hybrid search plus a cross-encoder, and refuse below a similarity of 0.25
- **Context:** on the 16 golden questions dense retrieval missed some exact policy identifiers and BM25 missed paraphrases; the retrieval table in the Part D report compares the four options.
- **Decision:** `hybrid+rerank` retrieval, and a refusal when the top dense cosine similarity is below 0.25, the lowest threshold with the best combined answered-and-refused rate.
- **Alternative considered:** dense retrieval alone (simplest) and a higher threshold (safer against out-of-scope questions but it refuses more valid ones).
- **Consequence:** one question about a delivery partner ranks outside the top 3 for every retriever (a vocabulary gap that an alias list or query rewrite would fix); with 16 golden and 8 out-of-scope questions the threshold choice is not precise.

## DR-8: Do not adopt per-city thresholds yet
- **Context:** the selection ratio between cities is 0.70, below the 0.80 line, and per-city thresholds cut the equal-opportunity difference from 0.20 to 0.02 at a cost of INR 5211 against INR 5230 per 1,000 orders.
- **Decision:** keep one cost-optimal threshold and repeat the fairness check on a larger window, because the chi-square tests across cities are not significant (p = 0.37 for the true-positive rate) and each city has only 25 to 41 cancellations.
- **Alternative considered:** per-city thresholds now; rejected because they would be fitted on very few positives and would treat customers differently on weak evidence.
- **Consequence:** the open fairness warning stays in the risk register until more data is available.

## Risk register
| risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) | medium | high | weekly PSI/KS monitoring; retraining rule in the report | ML owner |
| Wrong or invented support answer from the small model | high | medium | answer only from context, similarity threshold, human grading, escalate to support | support lead |
| Prompt injection or harmful input | medium | medium | two-level input guard, harmful-content policy, output guard | ML owner |
| Unfair treatment of a city or payment group | low-medium | high | fairness table on larger windows, human oversight in band C, no service refusal | responsible-AI reviewer |
| Leaking personal data in answers or logs | low | high | output masking, no identifiers or bodies in logs | data-protection owner |
| Model file loaded from an untrusted source | low | high | load only files built by the pipeline; verify the SHA-256 | platform engineer |
| Automatic judge approves wrong answers | high | medium | report the human-versus-judge gap, grade a sample by hand, do not use the judge as a release gate | ML owner |
| Contacting flagged customers biases future training labels | medium | medium | keep a small random group of flagged orders uncontacted; retrain on that group as well | ML owner |
| Threshold no longer cost-optimal after a cost change | medium | medium | re-run the cost sweep when INR 120 / INR 15 change | operations analyst |
