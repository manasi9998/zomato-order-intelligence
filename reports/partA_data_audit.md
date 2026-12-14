# Part A - Data foundation and statistical audit

All numbers in this report are printed by `scripts/partA_clean_and_audit.py`. Test data is used only to be cleaned, flagged and imputed with TRAIN-learned values; no fence, median, mode, skewness or test statistic below uses the test set.

## 1. Cleaning-step log

Missing cells = total missing across distance_km, prep_time_min, rider_load and weather.

| cleaning step | rows | missing cells (4 cols) |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |

Reading the log: the row count only falls where rows are really removed (400 exact duplicates in step 1, 40 impossible orders in step 4). The missing-cell count rises by 240 in step 2 because the text `NA` in weather was hiding genuine gaps from pandas; steps 3 and 4 do not change counts except that step 4 drops rows that happened to be missing 3 cells. `order_value_inr` and `items` are left alone beyond that, so the 120 extreme baskets survive for the anomaly work in Part C.

## 2. Full step log including outlier flagging and imputation

| cleaning step | rows | missing cells (4 cols) |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 flag outliers (train fences, rows kept) | 11960 | 1437 |
| 6 impute (train medians/mode) | 11960 | 0 |

## 3. Train/test split, outlier flags and imputation

Stratified 80/20 split on `cancelled`, seed 42: train = 9568 rows, test = 2392 rows. The split happens before any statistic is computed.

IQR fences for `order_value_inr`, computed on the training set only (Q1 = 404.0, Q3 = 1066.0, IQR = 662.0; lower = -589.0, upper = 2059.0). Flagged rows are kept, not removed or capped.

| set | rows | flagged is_value_outlier | share flagged |
|---|---|---|---|
| train | 9568 | 124 | 0.0130 |
| test | 2392 | 30 | 0.0125 |

The lower fence is negative (-589), so only the upper tail can flag anything. About 1.3% of train and 1.3% of test orders are flagged, similar shares, which is what a fence learned on train should give on a comparable test set. The flagged rows are mostly the injected abnormal baskets plus a few genuine large orders; they are kept because deleting them would hide the very signal Part C must detect.

Imputation values learned on train only and applied to both sets: distance_km = 3.56, prep_time_min = 18.2, rider_load = 2.0, weather = clear. Zero missing values remain in `train_imputed.csv` and `test_imputed.csv`; `train.csv` and `test.csv` keep their missing values (Part B pipelines impute inside cross-validation).

## 4. Merge and group tables (train only)

`train_imputed.csv` left-joined to restaurants (`indicator="_merge_restaurant"`) and customers (`indicator="_merge_customer"`, `customers.city` dropped first). No row is `left_only` in either indicator.

### 4a. Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### 4b. Percentage of orders with delivery_time_min above 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 5. NumPy cross-check (no loops over rows)

Boolean masks and axis operations on arrays taken from the same merged train frame.

Percentage of orders above 60 min per city (NumPy):

| city | pct_over_60_numpy |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

5 x 3 matrix of mean delivery time (rows = city, columns = weather):

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference to the pandas tables: percentage = 3.55e-15, matrix = 1.42e-14 (both asserted < 1e-6).

## 6. Exploratory analysis (train only)

### 6a. Skewness before and after a log transform (log1p)

| variable | skew raw | skew after log1p |
|---|---|---|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

Delivery time is only mildly right-skewed (0.72) and a log transform pushes it to about zero (-0.07), so models can use it as is. Order value is extremely right-skewed (10.6) because of the few very large baskets; the log transform reduces this a lot (0.67) but does not remove it, which tells us the extreme baskets are a separate group rather than just the tail of a lognormal distribution. Mean and standard-deviation based rules (z-scores) are therefore a poor fit for order value.

### 6b. Three features most correlated with delivery_time_min

| feature | pearson r with delivery_time_min |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

Distance is by far the strongest linear driver (r = 0.78); kitchen preparation time and the rider's current load follow with much weaker coefficients (0.37 and 0.19). A longer trip, a slower kitchen and a busier rider each add minutes, which is the common-sense ordering and a useful sanity check before modelling. Correlation only measures linear association; weather and peak hour act through shifts in level and are not captured by these numbers.

### 6c. Data-quality table

Counts are descriptive counts on the raw file after removing the 400 duplicates; no parameter is learned from them.

| dimension | defect found | affected rows/cells | fixed by |
|---|---|---|---|
| accuracy | 25 orders with 0 items and 15 with negative distance_km | 40 | step 4 (remove impossible values) |
| completeness | 1200 empty cells in distance_km/prep_time_min/rider_load and 240 weather values stored as text 'NA' | 1440 | step 2 (NA -> missing); remaining gaps imputed from train (task 4b) |
| consistency | 2400 dd/mm/YYYY timestamps, 1438 city values with wrong case/spaces/'Bangalore', 1200 order values stored as 'INR 1,240' text (4408 distinct rows affected) | 4408 | steps 2 and 3 (strings, types) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | none needed (asserted in task 3) |

Consistency is the largest defect by rows (formatting problems touch roughly a third of all orders) but also the easiest to fix because every variant maps unambiguously to one clean value. Completeness needs a judgement (imputation), and accuracy errors (impossible values) are removed because they cannot be repaired from the data. No timestamp is outside the stated window, so timeliness is clean.

## 7. Hypothesis tests (imputed train set, alpha = 0.05)

### Test 1 - clear vs rain delivery time

Normality (Shapiro-Wilk, 500-row random samples, seed 42): clear W = 0.9658, p = 2.17e-09; rain W = 0.9823, p = 9.23e-06. At least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test.

| field | value |
|---|---|
| H0 | mean (or distribution location) of delivery time is the same for clear and rain |
| H1 | it differs |
| test | Mann-Whitney U test |
| statistic | 89128.5000 |
| p-value | 4e-15 |
| alpha | 0.0500 |
| decision | reject H0: rain changes delivery time (rain orders average +6.8 min versus clear), so the customer-facing ETA must include weather |

Mean delivery time: clear 51.50 min, rain 58.28 min.

Type I error for this test: concluding that rain changes delivery time when it really does not. Type II error: failing to detect a real rain effect.

### Test 2 - delivery time across the five cities

The normality check of test 1 argues against a parametric test, so Kruskal-Wallis H test is used.

| field | value |
|---|---|
| H0 | delivery time has the same mean (location) in all five cities |
| H1 | at least one city differs |
| test | Kruskal-Wallis H test |
| statistic | 2.9936 |
| p-value | 0.559 |
| alpha | 0.0500 |
| decision | fail to reject H0: the data show no city effect on delivery time, so a single ETA approach for all five cities is defensible and city does not need special treatment (this does not prove cities are identical, only that any difference is too small to detect here) |

### Test 3 - payment_mode vs cancelled (chi-square test of independence)

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

| field | value |
|---|---|
| H0 | payment_mode and cancelled are independent |
| H1 | they are associated |
| test | chi-square test of independence (dof = 3) |
| statistic | 182.2249 |
| p-value | 2.92e-39 |
| alpha | 0.0500 |
| decision | reject H0: cancellation rates differ by payment mode (highest cod at 13.6%, lowest wallet at 4.2%), so payment mode is a useful risk signal for operations |

A significant association does not prove causation: payment mode can stand in for other factors (for example order value, distance or who chooses cash on delivery), so changing the payment mode would not necessarily change cancellations.

### Test 4 - 95% confidence interval for mean delivery time

| n | mean | s | CI lower | CI upper |
|---|---|---|---|---|
| 9568.0000 | 53.9166 | 14.5575 | 53.6249 | 54.2083 |

CI = x-bar +/- 1.96 * s / sqrt(n) = 53.917 +/- 0.292. Interpretation: if we repeated the sampling many times and built an interval each time, about 95% of those intervals would contain the true mean; it does not say that the true mean has a 95% chance of lying in this one interval.

