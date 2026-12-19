# Part E - Serving, MLOps, monitoring and responsible AI

<!-- BEGIN api -->
## 1. API (3.5 marks)

`app/main.py` (FastAPI): `GET /` (welcome), `GET /health` (`{"status": "ok"}`), `GET /info` (model names, versions, feature lists), `GET /metrics`, `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` (`cancel_probability`, `flag` from the saved threshold, `threshold`, `model_version`) and `POST /support/ask` (`answer`, `refused`, `sources`, `guardrail_decisions`: harmful-content policy, two-level injection check, retrieval with the similarity-threshold guard, output guard). Request bodies are Pydantic models (`items >= 1`, `distance_km > 0`, `weather` restricted to clear / rain / heavy_rain, `city` and `payment_mode` restricted to their allowed values, `promo_used` 0 or 1). The models are loaded once at start-up (lifespan) from `models/`.

**No training-serving skew.** Both saved pipelines start with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`; the training restaurant counts live inside that step of the pickle and are never recomputed from request data, and the service builds the same raw-column frame the pipelines were trained on. The serving feature list follows the Part B leakage register: no `prep_time_min` (not known when the estimate is shown), no outcome columns.

`tests/api_checks.py` (plain asserts with `with TestClient(app) as client:` so that start-up runs) checks: every endpoint returns 200 for valid input; an invalid body (`items = 0`, `weather = "snow"`) returns 422; for five complete rows of `data/test.csv` the API's ETA and cancel probability equal the offline pipelines' output to within 1e-9; both saved pipelines start with `build_features`; an injection attempt to `/support/ask` is refused. The run output is pasted in `docs/verification_log.md` (section 1), exit status 0.
<!-- END api -->

<!-- BEGIN packaging -->
## 2. Packaging (1.5 marks)

- `requirements.txt` pins every package that the code imports.
- `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/` (the prediction logs).
- `.dockerignore` keeps the image small (no `.git`, virtual environments, logs, reports, docs).
- `Dockerfile`: slim Python base (`python:3.13-slim`, the version the project was built on), `WORKDIR /app`, `requirements.txt` copied and installed **before** the code so the dependency layer is cached, the CPU build of torch via the CPU `--extra-index-url` option shown in the Dockerfile, then the code, and `uvicorn app.main:app --host 0.0.0.0 --port 8000`. No extra OS packages are needed (current XGBoost wheels bundle the OpenMP runtime).

Docker evidence: see `docs/verification_log.md` section 4. Docker is not installed on this machine, so the image build could not be executed and the Dockerfile is graded by reading it. Inside a container `/support/ask` has no Chroma store (gitignored, rebuilt by `scripts/partD_build_index.py`) and would return the refusal string with `refused: true`, which is acceptable.
<!-- END packaging -->

<!-- BEGIN gates -->
## 3. Release gates (2.5 marks)

`mlops/pipeline_gates.py` implements three gates; each returns pass/fail with reasons and the script exits non-zero when any gate fails:

1. **Data-quality gate** (on `data/train.csv`): no missing values after the pipeline's imputation, the exact expected feature count (18 raw model features; 30 and 35 preprocessed columns for the ETA and cancel pipelines), a binary `cancelled` target, no constant feature, minority-class share at least 5%.
2. **Model gate:** ETA test RMSE at least 30% below the baseline; cancel-risk precision-recall AUC at least twice the positive rate; no NaN in predicted probabilities.
3. **Output gate:** cancel-risk labels only 0 or 1; ETA predictions all positive.

The 5% minority-share threshold is a configurable parameter (`--min-minority-share`) and is relaxed for a naturally rare event because it is a data-quality screen, not a law of nature: a real cancellation rate of 1 to 2% is perfectly valid data, and rejecting it would block good data, while model quality is guarded separately by the PR-AUC gate.

**Passing run** (exit status 0):

```text
data-quality gate: PASS
    ok   raw feature count = 18 (expected 18)
    ok   eta: no missing values after imputation, 30 preprocessed columns (expected 30)
    ok   cancel: no missing values after imputation, 35 preprocessed columns (expected 35)
    ok   target `cancelled` is binary
    ok   no constant feature
    ok   minority-class share 0.065 >= 0.05
model gate: PASS
    ok   ETA RMSE 5.573 is 62.2% below baseline 14.750 (need >= 30%)
    ok   cancel PR-AUC 0.329 >= 2 x positive rate 0.131
    ok   no NaN in predicted probabilities or ETAs
output gate: PASS
    ok   cancel-risk labels only 0/1 (values seen: [0, 1])
    ok   all 2392 ETA predictions positive (min 22.12 min)
RELEASE GATES: PASS
```

**Deliberately failing run** (a copy of the training data with `distance_km` made constant; exit status 1, i.e. non-zero and the release is blocked):

```text
data-quality gate: FAIL
    ok   raw feature count = 18 (expected 18)
    ok   eta: no missing values after imputation, 30 preprocessed columns (expected 30)
    ok   cancel: no missing values after imputation, 35 preprocessed columns (expected 35)
    ok   target `cancelled` is binary
    FAIL constant feature column(s): ['distance_km', 'distance_band']
    ok   minority-class share 0.065 >= 0.05
model gate: PASS
    ok   ETA RMSE 5.573 is 62.2% below baseline 14.750 (need >= 30%)
    ok   cancel PR-AUC 0.329 >= 2 x positive rate 0.131
    ok   no NaN in predicted probabilities or ETAs
output gate: PASS
    ok   cancel-risk labels only 0/1 (values seen: [0, 1])
    ok   all 2392 ETA predictions positive (min 22.12 min)
RELEASE GATES: FAIL
```
<!-- END gates -->

<!-- BEGIN monitoring -->
## 4. Structured logging and metrics (2 marks)

Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored; sample lines are in `docs/verification_log.md`) with exactly these keys: `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`. Never the request body, personal data or any key (asserted: no request field name appears in any of the 200 lines). The ETA "confidence" is a nominal figure, 1 - (cross-validated RMSE 5.4 min / predicted ETA); for cancel-risk it is max(p, 1 - p); for the support assistant it is the top retrieval similarity.

`mlops/monitoring.py` keeps three metric types: a **counter** (total predictions, total errors; validation failures and exceptions count as errors), a **gauge** (share of the last 100 cancel-risk predictions that were flagged, now 0.10) and a **latency distribution**. They are served at `GET /metrics`.

200 simulated requests through the test client (100 `/predict/eta`, 100 `/predict/cancel-risk`; service-side latency):

| requests | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|---|
| 200.00 | 22.53 | 31.55 | 94.40 |

The P99 matters more than the average because the average hides the slowest requests: one request in a hundred that takes many times longer is invisible in the mean but is the one a customer waits for, and tail latency is what breaks timeouts and service-level objectives when thousands of orders arrive each hour.
<!-- END monitoring -->

<!-- BEGIN drift -->
## 5. Drift detection (2 marks)

Reference: `data/train.csv` (9568 rows, missing values ignored for the numeric tests; for weather a missing value is its own category: 193 of 9568 reference rows and 46 of 2392 test rows are missing). For each of the six numeric inputs I compute the two-sample Kolmogorov-Smirnov test and the Population Stability Index (10 bins with the reference quantiles as edges, duplicate edges dropped for features with few distinct values, 1e-4 added to empty bins; PSI = sum (actual share - expected share) x ln(actual share / expected share)). `prep_time_min` is excluded from the models by the leakage register but still monitored as a data input. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. `promo_used` has two values, all quantile edges collapse and it is a single bin, whose PSI is 0 by definition.

### (a) Reference vs the real test set

| feature | bins used | KS statistic | KS p-value | PSI | flag | note |
|---|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift | model feature |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift | model feature |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0031 | no drift | model feature |
| prep_time_min | 10 | 0.0144 | 0.8324 | 0.0030 | no drift | not a model feature |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift | model feature |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift | model feature |
| weather (4 categories) | 4 | nan | nan | 0.0007 | no drift | categorical, missing is its own category |

### (b) Reference vs a shifted copy of the test set

The shifted copy adds 4 km to `distance_km` and relabels rows of every other weather value (including missing weather) as `heavy_rain`, chosen at random with seed 42, until heavy rain is exactly 25% of the rows (rounded): 184 of 2392 rows were heavy rain, so 414 rows were relabelled to reach 598.

| category | reference (train) | test | shifted test |
|---|---|---|---|
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |

| feature | bins used | KS statistic | KS p-value | PSI | flag | note |
|---|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift | model feature |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift | model feature |
| distance_km | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift | model feature |
| prep_time_min | 10 | 0.0144 | 0.8324 | 0.0030 | no drift | not a model feature |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift | model feature |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift | model feature |
| weather (4 categories) | 4 | nan | nan | 0.2326 | significant drift | categorical, missing is its own category |

The unshifted test set shows no PSI above 0.2 for any input, as expected for a random split of the same data; the shifted copy shows significant drift in `distance_km` (PSI 4.89) and in the weather mix (PSI 0.23), which is what the monitor must catch.

**Retraining rule.** Investigate whenever any model input has PSI above 0.1 for two consecutive weekly windows, and retrain (then re-run the release gates) when any model feature has PSI above 0.2, or when the cancel-risk precision-recall AUC or the ETA RMSE measured on recent labelled orders falls below the gate thresholds. Drift alone does not prove the model is wrong, so a PSI alarm triggers an investigation first and labelled performance decides whether to retrain.
<!-- END drift -->

<!-- BEGIN responsible -->
## 6. Responsible AI (3 marks)

### (i) Fairness across cities (test set, threshold 0.63)

City is the only location-type attribute in the order data and is used here as the group variable (it is not a protected characteristic, but it can proxy for income and neighbourhood). Rates are computed per city; "selection rate" is the share of orders flagged.

| city | orders | actual cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1486 | 0.4545 | 0.1278 | 0.1948 |
| Delhi | 450 | 25 | 0.1156 | 0.5600 | 0.0894 | 0.2692 |
| Hyderabad | 426 | 29 | 0.1432 | 0.6207 | 0.1083 | 0.2951 |
| Mumbai | 525 | 29 | 0.1657 | 0.6552 | 0.1371 | 0.2184 |
| Pune | 473 | 41 | 0.1395 | 0.4634 | 0.1088 | 0.2879 |

| measure | value | reading |
|---|---|---|
| demographic parity difference (max - min selection rate) | 0.0502 | closer to 0 is fairer |
| equal-opportunity difference (max - min true-positive rate) | 0.2006 | closer to 0 is fairer |
| selection ratio (min / max selection rate) | 0.6973 | below 0.80 is flagged: FLAGGED |

**Reading.** Selection rates run from 11.6% (Delhi) to 16.6% (Mumbai); the selection ratio 0.70 is below the 0.80 line. The true-positive rates differ by 0.20 between cities. Each city has only 25 to 41 actual cancellations in the test set, so a single missed or caught order moves a city's true-positive rate by 3 to 4 percentage points: much of the gap can be noise rather than bias, and I would not call the model unfair or fair on this evidence alone. The selection ratio is flagged, so the result is a warning that needs follow-up, not a verdict: the check should be repeated on a larger window and the cause (for example differences in distance, rider load or payment mix between cities) investigated.

**Is the gap larger than chance?** A chi-square test of homogeneity across the five cities gives p = 0.37 for the true-positive rate, p = 0.18 for the false-positive rate and p = 0.27 for the selection rate (0.05 would be the usual cut-off). None of the three is significant, so the differences between cities are consistent with sampling noise, even though the selection ratio is below 0.80. The cities also differ in how often orders are really cancelled, from 5.5% (Mumbai) to 8.7% (Pune), but that does not explain the selection gap: Mumbai has the highest selection rate (16.6%) with a cancellation rate of 5.5%, while Pune, the city with the most real cancellations, is flagged at 14.0%. A more likely cause is the mix of distance, rider load and payment mode in each city, or chance, which is the follow-up named below. The cost of a flag falls on customers who would have completed their orders, so the false-positive rate is the measure of who bears the unnecessary calls.

**Mitigation and its trade-off.** Per-city thresholds chosen so that each city's true-positive rate is close to the overall one (0.54) bring the equal-opportunity difference from 0.20 to 0.02:

| city | per-city threshold | selection rate | true-positive rate |
|---|---|---|---|
| Bengaluru | 0.5800 | 0.1853 | 0.5455 |
| Delhi | 0.5700 | 0.1667 | 0.5600 |
| Hyderabad | 0.6400 | 0.1385 | 0.5517 |
| Mumbai | 0.7500 | 0.0724 | 0.5517 |
| Pune | 0.5700 | 0.1712 | 0.5366 |

The cost of this on the test set is INR 5211 per 1,000 orders against INR 5230 with the single threshold: equalising recall moves some cities away from their cost-optimal threshold, trading expected cost (and more or fewer false alarms in a city) for equal treatment. Because the per-city thresholds are fitted on very few positives, I would adopt them only after confirming the gap on more data, and I would keep the single cost-optimal threshold until then.

### (ii) Privacy

Every column of the six generated CSV files and every key of the two JSON files is classified below (38 entries; the script asserts that none is missing).

| file | column / key | classification | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique transaction id, links the row to a person via other systems |
| orders.csv | customer_id | direct identifier | pseudonymous customer key, joins to customers.csv |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a person |
| orders.csv | order_ts | quasi-identifier | exact time narrows down who ordered |
| orders.csv | city | quasi-identifier | location, useful in combination with time and value |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | quasi-identifier | unusual values single out an order |
| orders.csv | distance_km | quasi-identifier | distance to the delivery address leaks location |
| orders.csv | prep_time_min | non-identifying | kitchen process measure |
| orders.csv | rider_load | non-identifying | operational measure |
| orders.csv | weather | non-identifying | public context |
| orders.csv | payment_mode | non-identifying | category with four values |
| orders.csv | promo_used | non-identifying | binary flag |
| orders.csv | delivery_time_min | non-identifying | operational outcome |
| orders.csv | cancelled | non-identifying | outcome flag |
| orders.csv | refund_issued | non-identifying | outcome flag |
| restaurants.csv | restaurant_id | non-identifying | business id |
| restaurants.csv | cuisine | non-identifying | category |
| restaurants.csv | rating | non-identifying | aggregate |
| restaurants.csv | avg_prep_min | non-identifying | aggregate |
| restaurants.csv | price_tier | non-identifying | category |
| customers.csv | customer_id | direct identifier | pseudonymous customer key |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile, identifying in combination |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile |
| customers.csv | promo_share | quasi-identifier | behavioural profile |
| customers.csv | late_night_share | quasi-identifier | behavioural profile that reveals routines |
| interactions.csv | user_id | direct identifier | pseudonymous panel user key |
| interactions.csv | restaurant_id | non-identifying | business id |
| interactions.csv | rating | quasi-identifier | taste history can re-identify a user when joined with other data |
| tickets.csv | ticket_id | direct identifier | record id |
| tickets.csv | text | direct identifier | free text: customers may write names, phone numbers or addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | transaction id |
| help_center.json | doc_id | non-identifying | policy id |
| help_center.json | text | non-identifying | public policy wording |
| golden_set.json | question | non-identifying | synthetic question text |
| golden_set.json | expected_doc_id | non-identifying | policy id |

*Pseudonymisation* replaces direct identifiers with a token (for example a keyed hash) so records can still be linked to each other, and the original person can be re-identified by whoever holds the key or the mapping; *anonymisation* removes or generalises the data so irreversibly that no one can re-identify the person, which makes it no longer personal data.

**Decision for prediction logs: store no identifiers at all.** The logs in `logs/predictions.jsonl` hold only a timestamp, model version, endpoint, the prediction, a confidence value and latency. Nothing in monitoring needs to link a request to a customer, so the safest choice is not to collect identifiers (anonymous by design) instead of pseudonymising them; pseudonymous ids would still be personal data, would have to be protected and deleted on request, and would let the logs be joined with other tables. Request bodies are never logged. If debugging later needs per-customer traces, a keyed hash with a rotating key and a short retention period would be the fallback, approved by the data-protection owner first.

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (five decision records and a risk register) are generated by `scripts/partE_responsible_ai.py` from the saved models and test data.

### (iv) Human oversight policy

Thresholds come from the Part B Stage 2 cost sweep (`experiments/cancel_cost_sweep.csv`, training out-of-fold): the lower threshold 0.63 is the lowest-cost point (acting on orders above it is worth the INR 15 contact); the upper threshold 0.87 is the smallest threshold above it at which at least half of the flagged training orders were real cancellations (out-of-fold precision >= 0.5), the point where a more expensive human call is justified. Volumes are measured on the test set per 1,000 orders.

| band | probability range | action | orders per 1,000 | cancellation rate in band | cancellations per 1,000 orders | cost of acting INR/1,000 (15 per order) | cost of NOT acting INR/1,000 (120 per cancellation) | break-even cost per contact INR |
|---|---|---|---|---|---|---|---|---|
| A: low risk | 0.00 to 0.63 | no action | 856.61 | 0.04 | 30.10 | 0.00 | 3612.04 | 4.22 |
| B: elevated | 0.63 to 0.87 | proactive confirmation message to the customer (automated) | 127.09 | 0.21 | 26.34 | 1906.35 | 3160.54 | 24.87 |
| C: high risk | >= 0.87 | human support call before dispatch | 16.30 | 0.56 | 9.20 | 244.57 | 1103.68 | 67.69 |

Reading the bands together: band A holds 46% of all cancellations (30 of 66 per 1,000 orders), so this policy never touches almost half of the problem orders; that is the cost of keeping the number of contacts low and matches the recall at the chosen threshold. In band B, acting is worth about INR 1254 per 1,000 orders (3161 avoided against 1906 spent), and the automated message keeps that cheap. Band C is small (16 orders per 1,000), so a human team could realistically handle it, which is the reason for putting people there rather than in band B. Two cautions: these volumes come from one test set with 157 cancellations, so I would review the band edges monthly, and once the team starts contacting customers the cancellations it prevents disappear from the data, which biases the labels used for the next retraining; I would keep a small random group of flagged orders uncontacted to measure the real effect.

Cost reading: the INR 15 figure is the given cost of one proactive confirmation. The cost of a human call was not given, so the last column shows the break-even: a human call in band C is worth it as long as it costs less than that many rupees per contact, assuming the contact fully prevents the loss (an upper bound). Band A is left alone: acting there costs more than the cancellations it would catch. A person, not the model, decides in band C, and customers are never refused service or given a worse price because of a flag.
<!-- END responsible -->
