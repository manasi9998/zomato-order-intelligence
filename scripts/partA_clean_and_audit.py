"""Part A: clean -> split -> flag outliers -> impute -> merge -> numpy check -> EDA -> hypothesis tests.

Run from the repo root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py

Writes: data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv,
        reports/partA_data_audit.md
        
Every statistic in tasks 5-8 is learned from the TRAIN split only.

"""
import random

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (check_clean, clean_orders, flag_outliers, impute_train_test,
                          load_raw, missing_count)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

REPORT = []


def md_table(df, floatfmt="{:.4f}", index=False):
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def add(*parts):
    REPORT.extend(parts)


add("# Part A - Data foundation and statistical audit", "",
    "All numbers in this report are printed by `scripts/partA_clean_and_audit.py`. "
    "Test data is used only to be cleaned, flagged and imputed with TRAIN-learned values; "
    "no fence, median, mode, skewness or test statistic below uses the test set.", "")

# ---------------------------------------------------------------- tasks 2-3: cleaning
raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_clean(clean)
n_clean = len(clean)
print(f"All task-3 assertions passed. Cleaned row count: {n_clean}")

log_df = pd.DataFrame(log).rename(columns={"step": "cleaning step", "missing_cells": "missing cells (4 cols)"})
add("## 1. Cleaning-step log", "",
    "Missing cells = total missing across distance_km, prep_time_min, rider_load and weather.", "",
    md_table(log_df), "",
    f"Reading the log: the row count only falls where rows are really removed (400 exact duplicates in step 1, "
    f"{log[3]['rows'] - log[4]['rows']} impossible orders in step 4). The missing-cell count rises by "
    f"{log[2]['missing_cells'] - log[1]['missing_cells']} in step 2 because the text `NA` in weather was hiding "
    "genuine gaps from pandas; steps 3 and 4 do not change counts except that step 4 drops rows that happened to be missing "
    f"{log[3]['missing_cells'] - log[4]['missing_cells']} cells. `order_value_inr` and `items` are left alone beyond that, "
    "so the 120 extreme baskets survive for the anomaly work in Part C.", "")

# ---------------------------------------------------------------- task 4: split BEFORE any statistics
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print(f"train rows {len(train)}, test rows {len(test)}; "
      f"outliers flagged train={train.is_value_outlier.sum()} test={test.is_value_outlier.sum()}")
print("IQR fences (train only):", {k: round(v, 2) for k, v in fences.items()})

train_imp, test_imp, imp_stats = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("Imputation values (train only):", imp_stats, "| missing after imputation: 0")

log_df2 = pd.concat([log_df, pd.DataFrame([
    {"cleaning step": "5 flag outliers (train fences, rows kept)", "rows": len(train) + len(test),
     "missing cells (4 cols)": missing_count(train) + missing_count(test)},
    {"cleaning step": "6 impute (train medians/mode)", "rows": len(train_imp) + len(test_imp),
     "missing cells (4 cols)": missing_count(train_imp) + missing_count(test_imp)},
])], ignore_index=True)
add("## 2. Full step log including outlier flagging and imputation", "", md_table(log_df2), "")

add("## 3. Train/test split, outlier flags and imputation", "",
    f"Stratified 80/20 split on `cancelled`, seed {SEED}: train = {len(train)} rows, test = {len(test)} rows. "
    "The split happens before any statistic is computed.", "",
    "IQR fences for `order_value_inr`, computed on the training set only "
    f"(Q1 = {fences['q1']:.1f}, Q3 = {fences['q3']:.1f}, IQR = {fences['iqr']:.1f}; "
    f"lower = {fences['lower']:.1f}, upper = {fences['upper']:.1f}). Flagged rows are kept, not removed or capped.", "",
    md_table(pd.DataFrame({"set": ["train", "test"], "rows": [len(train), len(test)],
                           "flagged is_value_outlier": [int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())],
                           "share flagged": [train.is_value_outlier.mean(), test.is_value_outlier.mean()]})), "",
    f"The lower fence is negative ({fences['lower']:.0f}), so only the upper tail can flag anything. About "
    f"{train.is_value_outlier.mean():.1%} of train and {test.is_value_outlier.mean():.1%} of test orders are flagged, similar shares, "
    "which is what a fence learned on train should give on a comparable test set. The flagged rows are mostly the injected "
    "abnormal baskets plus a few genuine large orders; they are kept because deleting them would hide the very signal Part C must detect.", "",
    "Imputation values learned on train only and applied to both sets: " +
    ", ".join(f"{k} = {v}" for k, v in imp_stats.items()) + ". Zero missing values remain in `train_imputed.csv` and "
    "`test_imputed.csv`; `train.csv` and `test.csv` keep their missing values (Part B pipelines impute inside cross-validation).", "")

# ---------------------------------------------------------------- task 5: merge + pandas tables
tr = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])  # avoid a duplicate city column
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (m["_merge_restaurant"] != "left_only").all(), "orders without a restaurant"
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_customer"] != "left_only").all(), "orders without a customer"
print("Merge OK: no left_only rows in either indicator; merged shape", m.shape)

city_weather = (m.groupby(["city", "weather"])
                .agg(mean_delivery_min=("delivery_time_min", "mean"),
                     orders=("order_id", "count"),
                     cancel_rate=("cancelled", "mean")).reset_index())
pct60_pd = m.groupby("city")["delivery_time_min"].apply(lambda s: 100 * (s > 60).mean()).rename("pct_over_60")
add("## 4. Merge and group tables (train only)", "",
    "`train_imputed.csv` left-joined to restaurants (`indicator=\"_merge_restaurant\"`) and customers "
    "(`indicator=\"_merge_customer\"`, `customers.city` dropped first). No row is `left_only` in either indicator.", "",
    "### 4a. Mean delivery time, orders and cancellation rate by city and weather", "",
    md_table(city_weather), "",
    "### 4b. Percentage of orders with delivery_time_min above 60, by city", "",
    md_table(pct60_pd.reset_index()), "")

# ---------------------------------------------------------------- task 6: NumPy recomputation
t = m["delivery_time_min"].to_numpy()
c_arr = m["city"].to_numpy().astype(str)
w_arr = m["weather"].to_numpy().astype(str)
cities = np.array(sorted(m["city"].unique()))
weathers = np.array(["clear", "rain", "heavy_rain"])
CM = c_arr[None, :] == cities[:, None]                 # 5 x n Boolean masks
WM = w_arr[None, :] == weathers[:, None]               # 3 x n Boolean masks
pct60_np = 100 * ((t > 60)[None, :] & CM).sum(axis=1) / CM.sum(axis=1)
CW = CM[:, None, :] & WM[None, :, :]                   # 5 x 3 x n
mean_np = (CW * t).sum(axis=2) / CW.sum(axis=2)
mean_pd = (m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")
           .loc[cities, weathers].to_numpy())
d_pct = float(np.max(np.abs(pct60_np - pct60_pd.loc[cities].to_numpy())))
d_mat = float(np.max(np.abs(mean_np - mean_pd)))
assert d_pct < 1e-6 and d_mat < 1e-6
print(f"NumPy vs pandas max abs difference: pct>60 = {d_pct:.2e}, 5x3 matrix = {d_mat:.2e}")
add("## 5. NumPy cross-check (no loops over rows)", "",
    "Boolean masks and axis operations on arrays taken from the same merged train frame.", "",
    "Percentage of orders above 60 min per city (NumPy):", "",
    md_table(pd.DataFrame({"city": cities, "pct_over_60_numpy": pct60_np})), "",
    "5 x 3 matrix of mean delivery time (rows = city, columns = weather):", "",
    md_table(pd.DataFrame(mean_np, index=cities, columns=weathers), index=True).replace("| index |", "| city |"), "",
    f"Maximum absolute difference to the pandas tables: percentage = {d_pct:.2e}, matrix = {d_mat:.2e} (both asserted < 1e-6).", "")

# ---------------------------------------------------------------- task 7: EDA (train only)
add("## 6. Exploratory analysis (train only)", "")
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"variable": col, "skew raw": tr[col].skew(), "skew after log1p": np.log1p(tr[col]).skew()})
skew_df = pd.DataFrame(skew_rows)
add("### 6a. Skewness before and after a log transform (log1p)", "", md_table(skew_df), "",
    f"Delivery time is only mildly right-skewed ({skew_df.iloc[0,1]:.2f}) and a log transform pushes it to about zero "
    f"({skew_df.iloc[0,2]:.2f}), so models can use it as is. Order value is extremely right-skewed ({skew_df.iloc[1,1]:.1f}) "
    f"because of the few very large baskets; the log transform reduces this a lot ({skew_df.iloc[1,2]:.2f}) but does not remove it, "
    "which tells us the extreme baskets are a separate group rather than just the tail of a lognormal distribution. "
    "Mean and standard-deviation based rules (z-scores) are therefore a poor fit for order value.", "")
print(skew_df.to_string(index=False))

num_feats = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = tr[num_feats].corrwith(tr["delivery_time_min"]).rename("pearson r with delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
add("### 6b. Three features most correlated with delivery_time_min", "",
    md_table(top3.reset_index().rename(columns={"index": "feature"})), "",
    f"Distance is by far the strongest linear driver (r = {top3.iloc[0]:.2f}); kitchen preparation time and the rider's current load "
    f"follow with much weaker coefficients ({top3.iloc[1]:.2f} and {top3.iloc[2]:.2f}). A longer trip, a slower kitchen and a busier rider "
    "each add minutes, which is the common-sense ordering and a useful sanity check before modelling. Correlation only measures linear "
    "association; weather and peak hour act through shifts in level and are not captured by these numbers.", "")
print("Top-3 correlations:", top3.round(3).to_dict())

# data-quality table: descriptive counts of defects in the raw file (no parameters are learned from them)
dd = raw.drop_duplicates(keep="first")
ts_s = dd["order_ts"].astype(str)
dayfirst = ts_s.str.contains("/", regex=False)
city_s = dd["city"].astype(str)
city_bad = city_s != city_s.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
city_bad = city_bad | city_s.str.strip().str.title().eq("Bangalore")
val_text = dd["order_value_inr"].astype(str).str.contains("INR", regex=False)
consist = dayfirst | city_bad | val_text
n_items0 = int((dd["items"] == 0).sum())
n_negd = int((dd["distance_km"] < 0).sum())
n_nan_cells = int(dd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_na_text = int((dd["weather"].astype(str).str.strip() == "NA").sum())
n_untimely = int(((clean["order_ts"] < pd.Timestamp("2026-01-01")) |
                  (clean["order_ts"] > pd.Timestamp("2026-04-30 23:59"))).sum())
dq = pd.DataFrame([
    ["accuracy", f"{n_items0} orders with 0 items and {n_negd} with negative distance_km", n_items0 + n_negd, "step 4 (remove impossible values)"],
    ["completeness", f"{n_nan_cells} empty cells in distance_km/prep_time_min/rider_load and {n_na_text} weather values stored as text 'NA'", n_nan_cells + n_na_text, "step 2 (NA -> missing); remaining gaps imputed from train (task 4b)"],
    ["consistency", f"{int(dayfirst.sum())} dd/mm/YYYY timestamps, {int(city_bad.sum())} city values with wrong case/spaces/'Bangalore', {int(val_text.sum())} order values stored as 'INR 1,240' text ({int(consist.sum())} distinct rows affected)", int(consist.sum()), "steps 2 and 3 (strings, types)"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", n_untimely, "none needed (asserted in task 3)"],
], columns=["dimension", "defect found", "affected rows/cells", "fixed by"])
add("### 6c. Data-quality table", "",
    "Counts are descriptive counts on the raw file after removing the 400 duplicates; no parameter is learned from them.", "",
    md_table(dq), "",
    "Consistency is the largest defect by rows (formatting problems touch roughly a third of all orders) but also the easiest to fix "
    "because every variant maps unambiguously to one clean value. Completeness needs a judgement (imputation), and accuracy errors "
    "(impossible values) are removed because they cannot be repaired from the data. No timestamp is outside the stated window, so timeliness is clean.", "")
print(dq[["dimension", "affected rows/cells"]].to_string(index=False))

# ---------------------------------------------------------------- task 8: hypothesis tests (train only)
ALPHA = 0.05
add("## 7. Hypothesis tests (imputed train set, alpha = 0.05)", "")
clear = tr.loc[tr.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = tr.loc[tr.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sh_c, sh_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sh_c.pvalue > ALPHA and sh_r.pvalue > ALPHA

# test 1
if normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(clear, rain, equal_var=False)
else:
    t1_name = "Mann-Whitney U test"
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
dec1 = (f"reject H0: rain changes delivery time (rain orders average {rain.mean() - clear.mean():+.1f} min versus clear), "
        "so the customer-facing ETA must include weather"
        if t1.pvalue < ALPHA else "fail to reject H0: no evidence that rain changes delivery time, so weather need not drive the ETA")
add("### Test 1 - clear vs rain delivery time", "",
    f"Normality (Shapiro-Wilk, 500-row random samples, seed {SEED}): clear W = {sh_c.statistic:.4f}, p = {sh_c.pvalue:.3g}; "
    f"rain W = {sh_r.statistic:.4f}, p = {sh_r.pvalue:.3g}. "
    + ("Both look normal, so a t-test is used." if normal else
       "At least one sample rejects normality, so the rank-based Mann-Whitney U test is used instead of the t-test."), "",
    md_table(pd.DataFrame([
        ["H0", "mean (or distribution location) of delivery time is the same for clear and rain"],
        ["H1", "it differs"],
        ["test", t1_name],
        ["statistic", f"{t1.statistic:.4f}"],
        ["p-value", f"{t1.pvalue:.3g}"],
        ["alpha", ALPHA],
        ["decision", dec1],
    ], columns=["field", "value"])), "",
    f"Mean delivery time: clear {clear.mean():.2f} min, rain {rain.mean():.2f} min.", "",
    "Type I error for this test: concluding that rain changes delivery time when it really does not. "
    "Type II error: failing to detect a real rain effect.", "")
print(f"T1 {t1_name}: stat={t1.statistic:.4f} p={t1.pvalue:.3g} | shapiro p clear={sh_c.pvalue:.3g} rain={sh_r.pvalue:.3g}")

# test 2
groups = [g["delivery_time_min"].to_numpy() for _, g in tr.groupby("city")]
if normal:
    t2_name, t2 = "one-way ANOVA", stats.f_oneway(*groups)
else:
    t2_name, t2 = "Kruskal-Wallis H test", stats.kruskal(*groups)
dec2 = ("reject H0: delivery time differs by city, so city-specific ETA handling and capacity planning are worthwhile"
        if t2.pvalue < ALPHA else "fail to reject H0: the data show no city effect on delivery time, so a single ETA approach "
        "for all five cities is defensible and city does not need special treatment (this does not prove cities are identical, only that any difference is too small to detect here)")
add("### Test 2 - delivery time across the five cities", "",
    f"The normality check of test 1 {'supports' if normal else 'argues against'} a parametric test, so {t2_name} is used.", "",
    md_table(pd.DataFrame([
        ["H0", "delivery time has the same mean (location) in all five cities"],
        ["H1", "at least one city differs"],
        ["test", t2_name],
        ["statistic", f"{t2.statistic:.4f}"],
        ["p-value", f"{t2.pvalue:.3g}"],
        ["alpha", ALPHA],
        ["decision", dec2],
    ], columns=["field", "value"])), "")
print(f"T2 {t2_name}: stat={t2.statistic:.4f} p={t2.pvalue:.3g}")

# test 3
obs = pd.crosstab(tr["payment_mode"], tr["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
_rates = (obs[1] / obs.sum(axis=1))
dec3 = (f"reject H0: cancellation rates differ by payment mode (highest {_rates.idxmax()} at {_rates.max():.1%}, "
        f"lowest {_rates.idxmin()} at {_rates.min():.1%}), so payment mode is a useful risk signal for operations"
        if p3 < ALPHA else "fail to reject H0: no evidence that cancellation depends on payment mode")
add("### Test 3 - payment_mode vs cancelled (chi-square test of independence)", "",
    "Observed frequencies:", "", md_table(obs, index=True), "",
    "Expected frequencies under independence:", "", md_table(exp_df, floatfmt="{:.2f}", index=True), "",
    md_table(pd.DataFrame([
        ["H0", "payment_mode and cancelled are independent"],
        ["H1", "they are associated"],
        ["test", f"chi-square test of independence (dof = {dof})"],
        ["statistic", f"{chi2:.4f}"],
        ["p-value", f"{p3:.3g}"],
        ["alpha", ALPHA],
        ["decision", dec3],
    ], columns=["field", "value"])), "",
    "A significant association does not prove causation: payment mode can stand in for other factors "
    "(for example order value, distance or who chooses cash on delivery), so changing the payment mode "
    "would not necessarily change cancellations.", "")
print(f"T3 chi2={chi2:.4f} dof={dof} p={p3:.3g}")

# test 4
x = tr["delivery_time_min"]
n, mean, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
add("### Test 4 - 95% confidence interval for mean delivery time", "",
    md_table(pd.DataFrame([[n, mean, s, mean - half, mean + half]],
                          columns=["n", "mean", "s", "CI lower", "CI upper"])), "",
    f"CI = x-bar +/- 1.96 * s / sqrt(n) = {mean:.3f} +/- {half:.3f}. "
    "Interpretation: if we repeated the sampling many times and built an interval each time, about 95% of those "
    "intervals would contain the true mean; it does not say that the true mean has a 95% chance of lying in this one interval.", "")
print(f"T4 CI95 = ({mean - half:.3f}, {mean + half:.3f}), mean={mean:.3f}, n={n}")

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(REPORT) + "\n")
print("Wrote reports/partA_data_audit.md")
