# Part B, Stage 1 - Delivery-time (ETA) regression

All numbers come from `scripts/partB_eta.py`. The test set is never used to choose anything; it appears only in the baseline, in clearly labelled reporting figures, and in the single `FINAL` row of `experiments/experiment_log.csv`.

## 1. Problem framing

| item | value |
|---|---|
| business brief | show customers a delivery time they can trust |
| target | `delivery_time_min` (minutes from order to delivery) |
| problem type | supervised regression |
| success metric | RMSE in minutes (penalises large misses, the ones that make a customer lose trust) |
| baseline | predict the training mean (53.92 min) for every order |
| baseline test RMSE (reporting figure) | 14.750 min |
| success criterion | final test RMSE at least 30% below baseline, i.e. at most 10.325 min |

## 2. Features and leakage register

`build_features(df, freq_counts)` (in `src/features.py`) joins `restaurants.csv`, extracts the hour and a peak-hour flag (19 to 21 inclusive), encodes the hour as sine/cosine, frequency-encodes `restaurant_id` from a dictionary of training-set order counts (unknown id -> 0), adds the interaction `dist_x_rain = distance_km x (weather is rain or heavy_rain)` and the binned feature `distance_band` (short < 3 km, medium 3 to < 6 km, long >= 6 km, `missing` when the distance is unknown). It is the first step of every saved pipeline, `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the counts travel inside the pickle and are never recomputed from new data. The counts use no target, so computing them once on the whole training set is acceptable. After it come imputation (median / most frequent), scaling and one-hot encoding, all fitted on training data only; `OneHotEncoder(handle_unknown="ignore")` is used, with `drop="first"` for the linear-family models.

Model features (18): numeric = distance_km, rider_load, items, order_value_inr, promo_used, hour_sin, hour_cos, is_peak, dist_x_rain, rest_rating, rest_avg_prep_min, rest_price_tier, rest_freq; categorical = weather, payment_mode, city, cuisine, distance_band.

### Leakage register (columns of orders.csv not used as model input)

| column | decision | reason |
|---|---|---|
| order_id | excluded | pure identifier, no causal link to delivery time; would let a flexible model memorise rows |
| customer_id | excluded | high-cardinality identifier; customer attributes are not part of this model |
| restaurant_id | used only indirectly | never fed raw; it is used for the restaurants.csv join and for the training-frequency encoding |
| order_ts | used only indirectly | reduced to hour, peak flag and sine/cosine of the hour; the raw timestamp is not a feature |
| delivery_time_min | target | the quantity being predicted |
| cancelled | excluded | outcome recorded after the order is placed (and a cancelled order has no real delivery); unknown when the estimate is shown |
| refund_issued | excluded | recorded after the outcome and equal to 1 for every cancelled order; direct leakage |
| prep_time_min | excluded | the actual kitchen time is only known once the food is prepared, after the estimate has to be shown. The restaurant's long-run average preparation time (`avg_prep_min` from restaurants.csv) is known in advance and is used instead |
| rider_load | kept | orders already assigned to the rider is part of the dispatch state when the estimate is computed. If the estimate had to be shown before a rider is matched, serving would substitute the zone's current average load (documented risk) |
| is_value_outlier | excluded | bookkeeping flag added in Part A; no information beyond order_value_inr |

## 3. Linear and distance-based models

Linear regression on the full-rank design: the preprocessed matrix has 30 columns and, with an intercept column, `np.linalg.matrix_rank` = 31 = 30 + 1 (full column rank, thanks to `drop="first"`).

Three largest coefficients by absolute value (numeric features are standardised, so their coefficients are minutes per standard deviation; a dummy's coefficient is a difference from its baseline category):

| feature | coefficient (min) | meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.8960 | heavy_rain is +13.90 min versus the baseline category 'clear' of weather, all else equal |
| num__distance_km | 11.0024 | +1 unit of distance_km adds +4.06 min (= +11.00 min per standard deviation, all else equal) |
| cat__weather_rain | 5.8285 | rain is +5.83 min versus the baseline category 'clear' of weather, all else equal |

Weather dominates the largest coefficients. Heavy rain adds about 13.9 minutes compared with clear weather, rain about 5.8, and distance adds 11.0 minutes per standard deviation. This matches how a delivery business would expect time to behave, so the linear model is easy to explain.

kNN (standardised features), k chosen from the odd values 3 to 31 by 5-fold CV (shuffled, seed 42) on the training set:

| k | mean CV RMSE | std |
|---|---|---|
| 3.0000 | 8.1153 | 0.2014 |
| 5.0000 | 7.6956 | 0.2156 |
| 7.0000 | 7.5020 | 0.2403 |
| 9.0000 | 7.4365 | 0.2630 |
| 11.0000 | 7.3977 | 0.2555 |
| 13.0000 | 7.3856 | 0.2589 |
| 15.0000 | 7.3846 | 0.2523 |
| 17.0000 | 7.3865 | 0.2589 |
| 19.0000 | 7.3999 | 0.2595 |
| 21.0000 | 7.4128 | 0.2504 |
| 23.0000 | 7.4417 | 0.2457 |
| 25.0000 | 7.4692 | 0.2524 |
| 27.0000 | 7.4852 | 0.2437 |
| 29.0000 | 7.4981 | 0.2393 |
| 31.0000 | 7.5162 | 0.2394 |

Chosen k = 15.

## 4. Regularisation

Penalty strength chosen by 5-fold CV over a logarithmic grid of 13 values from 1e-4 to 1e2 (mean CV RMSE per alpha; ElasticNet uses l1_ratio 0.5):

| alpha | Ridge | Lasso | ElasticNet |
|---|---|---|---|
| 0.0001 | 5.406 | 5.406 | 5.406 |
| 0.0003162 | 5.406 | 5.406 | 5.406 |
| 0.001 | 5.406 | 5.406 | 5.406 |
| 0.003162 | 5.406 | 5.405 | 5.407 |
| 0.01 | 5.406 | 5.404 | 5.419 |
| 0.03162 | 5.406 | 5.41 | 5.495 |
| 0.1 | 5.406 | 5.461 | 5.729 |
| 0.3162 | 5.406 | 5.779 | 6.21 |
| 1 | 5.406 | 6.488 | 7.586 |
| 3.162 | 5.406 | 8.674 | 10.64 |
| 10 | 5.407 | 13.5 | 13.65 |
| 31.62 | 5.415 | 14.56 | 14.56 |
| 100 | 5.467 | 14.56 | 14.56 |

| model | chosen alpha |
|---|---|
| Ridge | 1 |
| Lasso | 0.01 |
| ElasticNet | 0.001 |

At the chosen alpha Lasso sets exactly 10 of 30 coefficients to zero: num__items, num__hour_sin, num__rest_rating, num__rest_freq, cat__payment_mode_cod, cat__payment_mode_wallet, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__cuisine_Pizza. A zeroed dummy means that category is no different from its baseline category; a zeroed numeric feature adds nothing once the others are in the model. In this data that is plausible: delivery time depends on a few physical factors (distance, weather, kitchen time, rider load), so who is ordering, how they pay or what they order adds little once those are known. Lasso can do this because its L1 penalty has corners on the axes, so the optimum often lands exactly at zero; Ridge's squared (L2) penalty is smooth and only shrinks coefficients toward zero without reaching it.

## 5. Tree ensembles

ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` -> 7654 fit rows / 1914 validation rows. It is defined once in `src/features.py` and reused for every `val_rmse`, the forest comparison and XGBoost early stopping.

| measure | value |
|---|---|
| random forest out-of-bag R2 (fit on the 80% part) | 0.8357 |
| random forest R2 on the 20% ETA validation split | 0.8336 |
| random forest R2 on the test set (reporting figure only) | 0.8298 |

The out-of-bag and validation R-squared values are close (0.836 vs 0.834), so the forest is not overfitting and the out-of-bag estimate is a trustworthy stand-in for held-out performance when no spare data is available.

XGBoost (learning rate 0.05, depth 4, early stopping with patience 50 evaluated on the same validation split): best iteration = 152, validation RMSE = 5.524. Early stopping is used only for this fit, never inside cross-validation.

Five most important features of the random forest (computed on the 80% fit / 20% validation split):

Impurity-based importance:

| feature | importance |
|---|---|
| num__distance_km | 0.6918 |
| num__rest_avg_prep_min | 0.1286 |
| num__dist_x_rain | 0.0581 |
| num__rider_load | 0.0271 |
| num__is_peak | 0.0234 |

Permutation importance (validation split, 5 repeats, drop in R2):

| feature | importance |
|---|---|
| num__distance_km | 1.0313 |
| num__rest_avg_prep_min | 0.2014 |
| num__dist_x_rain | 0.0898 |
| num__rider_load | 0.0402 |
| num__is_peak | 0.0390 |

The two rankings can disagree because impurity importance is computed on the training data and favours features with many split points, and it splits credit between correlated features, whereas permutation importance measures the loss of accuracy on held-out data when one feature is scrambled. Here the two rankings agree on the same five features in the same order, led by `num__distance_km` (69% of the impurity importance); with one dominant feature there is little room to disagree.

## 6. Validation protocol, tuning and experiment tracking

Protocol: every model is scored by 5-fold shuffled CV on the training set (seed 42) and by a fit on the 80% part scored on the 20% ETA validation split. A `GridSearchCV` (random forest, 3 depths x 3 leaf sizes = 9 configurations) and a `RandomizedSearchCV` (XGBoost, 20 sampled configurations) were run; every configuration is logged. XGBoost early stopping is never used inside a cross-validated estimator. `experiments/experiment_log.csv` has 36 runs plus one `FINAL` row; `data_version` is the SHA-256 of `data/train.csv` (`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`).

Eight best runs by mean CV RMSE:

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| R04_lasso | Lasso | 5.4035 | 0.1652 | 5.4087 |
| R05_enet | ElasticNet | 5.4059 | 0.1654 | 5.4147 |
| R03_ridge | Ridge | 5.4060 | 0.1654 | 5.4166 |
| R01_linear | LinearRegression | 5.4060 | 0.1653 | 5.4172 |
| S11_xgb_random | XGBRegressor | 5.5232 | 0.1883 | 5.4960 |
| R07_xgb_es | XGBRegressor | 5.5462 | 0.1677 | 5.5236 |
| S19_xgb_random | XGBRegressor | 5.5855 | 0.1957 | 5.5155 |
| S10_xgb_random | XGBRegressor | 5.5960 | 0.1763 | 5.5491 |

The chosen model is **Lasso** (R04_lasso), selected by the lowest mean CV RMSE (5.404); its parameters are in the `FINAL` row. It was refit on the whole training set and evaluated once on the test set.

A regularised linear model beat the best XGBoost run (mean CV RMSE 5.40 vs 5.52). I think this is because `data/generate_data.py` builds delivery time as a linear formula in distance, preparation time, rider load, weather and the peak-hour flag plus noise, so flexible tree models have nothing extra to learn. On real data with strong interactions I would expect trees to do better, so this result should not be read as 'linear models are better'.

### Final result and success criterion

| quantity | value |
|---|---|
| baseline test RMSE (min) | 14.7496 |
| target: at most (min) | 10.3247 |
| FINAL test RMSE (min) | 5.5731 |
| FINAL test MAE (min) | 4.1546 |
| FINAL test R2 | 0.8572 |
| reduction vs baseline | 62.2% |
| criterion (>= 30%) | MET |

## 7. Residual and segment analysis (test set, final model)

Residual = actual - predicted. Mean = 0.012 min, standard deviation = 5.573 min. Distance bands: short < 3 km, medium 3 to < 6 km, long >= 6 km; orders with unknown distance fall in no band and get their own row.

| segment | orders | RMSE (min) | residual SD (min) |
|---|---|---|---|
| all test orders | 2392 | 5.5731 | 5.5731 |
| city: Bengaluru | 518 | 5.3264 | 5.3264 |
| city: Delhi | 450 | 5.4223 | 5.4188 |
| city: Hyderabad | 426 | 5.4237 | 5.4234 |
| city: Mumbai | 525 | 5.4165 | 5.4127 |
| city: Pune | 473 | 6.2429 | 6.2357 |
| distance: short | 943 | 4.3507 | 4.3492 |
| distance: medium | 869 | 4.9443 | 4.9436 |
| distance: long | 489 | 5.9262 | 5.9260 |
| distance missing | 91 | 14.0750 | 14.0737 |

The spread of errors widens with distance (residual SD 4.35 < 4.94 < 5.93 min for short, medium, long). A single point estimate therefore overstates certainty for long trips; the app should show a range that widens with distance.

In plain terms: a typical estimate is off by about 4.2 minutes (MAE), and large misses are around 5.6 minutes (RMSE), a 62% improvement on the 14.7-minute baseline.

Limitations: the least reliable segment is orders with a missing distance, where the RMSE is 14.1 minutes (91 test orders), because the model falls back on the typical distance and loses its strongest feature. Among the segments with a known distance, `city: Pune` is weakest (RMSE 6.24 min). The app should therefore ask for the address before showing an estimate. The model also cannot see unusual events (road closures, restaurant delays beyond the average preparation time), and it is trained on synthetic data from one 4-month window.

## 8. Artefact

| item | value |
|---|---|
| file | models/eta_pipeline.joblib |
| size | 0.00 MB (limit 25 MB), saved with `joblib.dump(..., compress=3)` |
| SHA-256 | `79573f23b5e5b746786db95ebd39facdf8a672409ec92e47b698b2b919542d31` |
| first step | `build_features` via `FunctionTransformer(..., kw_args={'freq_counts': ...})` |
| reload check | loaded and predicted 5 rows of data/test.csv: [49.93, 59.04, 57.33, 37.49, 58.14] |

Security note: a joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.

