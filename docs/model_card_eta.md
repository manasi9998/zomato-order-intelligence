# Model card - ETA (delivery-time) model

*Synthetic exercise: all data is generated; no real platform data or policy is involved.*

## Intended use
Show a customer an estimated delivery time at order time. Not intended for rider performance management or pay, and not validated for any real city, season or platform.

## Model
`models/eta_pipeline.joblib`: `build_features` -> imputation / scaling / one-hot -> Lasso regression (params `{"alpha": 0.01}`). Chosen by the lowest 5-fold CV RMSE among 36 logged runs; trained on the whole training set. Never load a model file from an untrusted source.

## Training data
`data/train.csv`: 9,568 cleaned synthetic orders (stratified 80% split, seed 42), January to April 2026, five cities, SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Missing values are imputed inside the pipeline with training statistics. Excluded as leakage: order id, customer id, cancelled, refund_issued, the target, and the actual `prep_time_min` (unknown at order time); the restaurant's average preparation time is used instead.

## Metrics (test set, evaluated once)
RMSE 5.57 min, MAE 4.15 min, R2 0.857; the training-mean baseline has RMSE 14.75 min, so the model is 62.2% better.

By segment:

| segment | orders | RMSE (min) | MAE (min) |
|---|---|---|---|
| all test orders | 2392 | 5.5731 | 4.1546 |
| city: Bengaluru | 518 | 5.3264 | 4.1218 |
| city: Delhi | 450 | 5.4223 | 4.0198 |
| city: Hyderabad | 426 | 5.4237 | 3.8801 |
| city: Mumbai | 525 | 5.4165 | 4.0955 |
| city: Pune | 473 | 6.2429 | 4.6314 |
| distance: short | 943 | 4.3507 | 3.4820 |
| distance: medium | 869 | 4.9443 | 3.9190 |
| distance: long | 489 | 5.9262 | 4.6995 |
| distance: missing | 91 | 14.0750 | 10.4463 |

## Limitations
Orders with a missing distance are predicted much worse (RMSE 14.1 min) because the model has to guess the most important input; errors grow with distance, so the app should show a range for long trips and ask for the address before showing an estimate; the data come from a linear generator, so real traffic, road closures and kitchen delays are absent and real performance would be lower.

## Ethical considerations
An optimistic ETA can pressure riders and an overly cautious one can lose customers; show a range for long trips rather than a single number. RMSE by city ranges from 5.33 to 6.24 min (see the table); no protected group is in the data, so none could be tested. Do not use the ETA to rank or penalise riders.
