# Decision records and risk register

*(Written for the synthetic capstone; edit the wording into your own.)*

## DR-1: Exclude the realised preparation time and outcome columns from the features
- **Context:** `prep_time_min` is the actual kitchen time; `refund_issued` and `delivery_time_min` only exist after the outcome. Using them gives excellent but fake scores (ROC-AUC 0.998 with the two outcome columns against about 0.81 without).
- **Decision:** the saved pipelines keep only order-time information; the restaurant's average preparation time stands in for the actual one. `prep_time_min` is still monitored for drift.
- **Consequence:** honest, lower metrics (ETA RMSE 5.57 min); orders with missing distance are the weakest segment.

## DR-2: Serve XGBoost for cancellation risk, keep the neural network as a challenger
- **Context:** the PyTorch MLP and the XGBoost model were compared on the same test orders with the same cost rule.
- **Decision:** serve XGBoost: lower cost per 1,000 orders, higher precision-recall AUC, exact SHAP explanations, no torch dependency in the image.
- **Consequence:** the network stays in the repository for re-evaluation if more data or features arrive.

## DR-3: Set the decision threshold by business cost, not at 0.5
- **Context:** a missed cancellation costs INR 120, an unnecessary confirmation INR 15, and the positive class is 6.5%.
- **Decision:** threshold 0.63, the minimum of the training out-of-fold cost curve; bands for human oversight derived from the same curve.
- **Consequence:** the threshold is only as good as the assumed costs and must be revisited when the costs change.

## DR-4: Use a local small language model with strong guardrails and a similarity threshold
- **Context:** no paid or hosted model is allowed; the 0.5-billion-parameter model sometimes answers wrongly and is a poor judge of its own answers.
- **Decision:** answer only from retrieved policy text, refuse below a similarity threshold, run input and output guards, and treat the judge as a rough signal checked by a human.
- **Consequence:** some valid questions are refused and some answers remain wrong; a human grading step is part of the evaluation.

## DR-5: Log no identifiers and no request bodies
- **Context:** prediction logs are needed for latency and drift monitoring, not for tracing customers.
- **Decision:** log timestamp, model version, endpoint, prediction, confidence and latency only.
- **Consequence:** simple privacy position; per-customer debugging is not possible from the logs.

## Risk register
| risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) | medium | high | weekly PSI/KS monitoring; retraining rule in the report | ML owner |
| Wrong or invented support answer from the small model | high | medium | answer only from context, similarity threshold, human grading, escalate to support | support lead |
| Prompt injection or harmful input | medium | medium | two-level input guard, harmful-content policy, output guard | ML owner |
| Unfair treatment of a city or payment group | low-medium | high | fairness table on larger windows, human oversight in band C, no service refusal | responsible-AI reviewer |
| Leaking personal data in answers or logs | low | high | output masking, no identifiers or bodies in logs | data-protection owner |
| Model file loaded from an untrusted source | low | high | load only files built by the pipeline; verify the SHA-256 | platform engineer |
| Threshold no longer cost-optimal after a cost change | medium | medium | re-run the cost sweep when INR 120 / INR 15 change | operations analyst |
