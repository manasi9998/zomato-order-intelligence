"""Part C: customer segmentation + PCA, abnormal-basket detection, item-based recommender.

Run from the repo root:  PYTHONPATH=. python scripts/partC_intelligence.py
Writes reports/partC_customer_intelligence.md.
"""
import random

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.anomaly import iqr_flags, isolation_forest_flags, score, zscore_flags
from src.recommender import ItemCF
from src.reporting import Report, md_table
from src.segmentation import dunn_index, kmeans_fit

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
rep = Report()
rep.add("# Part C - Customer segmentation, anomaly detection and restaurant recommendation", "",
        "All numbers come from `scripts/partC_intelligence.py`.", "")

# ------------------------------------------------------------------ 1. segmentation
cust = pd.read_csv("data/customers.csv")
COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
scaler = StandardScaler()
X = scaler.fit_transform(cust[COLS])
rows, models = [], {}
for k in range(2, 8):
    km = kmeans_fit(X, k, SEED)
    models[k] = km
    rows.append({"K": k, "within-cluster SS": km.inertia_, "Dunn index": dunn_index(X, km.labels_)})
k_df = pd.DataFrame(rows)
best_dunn_k = int(k_df.loc[k_df["Dunn index"].idxmax(), "K"])
biggest_drop_k = int(k_df.loc[(k_df["within-cluster SS"].shift(1) - k_df["within-cluster SS"]).iloc[1:].idxmax(), "K"])
K = best_dunn_k
print(k_df.to_string(index=False))
print(f"Chosen K = {K} (largest WCSS drop at K={biggest_drop_k}, highest Dunn at K={best_dunn_k})")
w = k_df.set_index("K")["within-cluster SS"]
rep.add("## 1. K-Means on the four standardised behaviour columns", "",
        f"`StandardScaler` on {', '.join(COLS)}; `KMeans(n_init=10, random_state=42)`. The Dunn index is computed from its definition "
        "(minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster).", "",
        md_table(k_df), "",
        f"Elbow: within-cluster SS falls from {w[2]:.0f} (K=2) to {w[3]:.0f} (K=3), a drop of {1 - w[3] / w[2]:.0%}, and then only to {w[4]:.0f} at K=4 "
        f"({1 - w[4] / w[3]:.0%} further), after which the curve flattens, so the elbow is at K={biggest_drop_k}. The Dunn index agrees: it peaks at K={best_dunn_k} "
        f"({k_df.set_index('K').loc[best_dunn_k, 'Dunn index']:.3f}) and collapses to about {k_df.set_index('K').loc[4, 'Dunn index']:.2f} for K=4 and beyond, "
        "meaning that from K=4 on the clusters touch (splitting a compact group puts neighbouring points in different clusters). "
        f"WCSS alone would always keep falling as K grows; only the pair together points clearly to **K = {K}**.", "")

# ------------------------------------------------------------------ 2. profiles and PCA
km = models[K]
cust["segment_id"] = km.labels_
prof = cust.groupby("segment_id")[COLS].mean()
prof.insert(0, "customers", cust.groupby("segment_id").size())
names = {}
if K == 3:
    late = prof["late_night_share"].idxmax()
    promo = prof.drop(index=late)["promo_share"].idxmax()
    other = [i for i in prof.index if i not in (late, promo)][0]
    names = {late: "Night-owl high spenders", promo: "High-frequency promo users", other: "Light users"}
else:
    names = {i: f"Segment {i}" for i in prof.index}
actions = {
    "Night-owl high spenders": "keep enough riders and open kitchens after 11 pm in the cities where these customers live (operations) and offer priority delivery as a paid perk; risk: late-night rider cost is high, so check the margin per order first",
    "High-frequency promo users": "offer promos only in off-peak hours, when riders are idle (operations); risk: these customers may reduce their orders instead of moving them to the off-peak slot",
    "Light users": "test a one-time 'order this week' offer, such as free delivery above a low minimum, with the segment split into two groups and orders per month compared after 4 weeks (marketing analytics); risk: at about 3 orders a month per customer the difference is noisy, so use the whole segment",
}
prof_df = prof.round(2).copy()
prof_df.insert(0, "segment", [names[i] for i in prof_df.index])
prof_df["recommended action"] = [actions.get(names[i], "define an action after profiling") for i in prof_df.index]
prof_df = prof_df.reset_index(drop=True)
_sizes = prof_df["customers"].tolist()
seg_comment = (f"The three segments separate on different behaviours, not on one scale: frequency and promo use (the high-frequency promo users order about "
               f"{prof_df['monthly_orders'].max():.0f} times a month with a promo share of {prof_df['promo_share'].max():.0%}), basket size and late-night share "
               f"(the night-owl high spenders), and low activity (the light users, {prof_df['monthly_orders'].min():.0f} orders a month). The segment sizes "
               f"({', '.join(str(n) for n in sorted(_sizes))} customers) are close to the 20%, 35% and 45% mixing proportions that `data/generate_data.py` used to create "
               "the customers, so K-Means recovered the hidden groups well. The business names and actions are my reading of those means, not something the algorithm "
               "produces, and on real data the groups would overlap far more.")

pca = PCA(random_state=SEED).fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent2 = pca.transform(km.cluster_centers_)[:, :2]
pca_df = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                       "cumulative": np.cumsum(evr)})
cent_df = pd.DataFrame({"segment": [names[i] for i in range(K)], "PC1": cent2[:, 0], "PC2": cent2[:, 1]})
print(prof_df.drop(columns="recommended action").to_string(index=False))
print(f"PCA explained variance ratios {np.round(evr, 4).tolist()} (sum {evr.sum():.6f}); components for 95%: {n95}")
rep.add(f"## 2. Segment profiles (K = {K}) and PCA", "",
        "Means of the original (unscaled) features per segment:", "", md_table(prof_df), "",
        seg_comment, "",
        "PCA on the same four standardised features:", "", md_table(pca_df), "",
        f"The ratios sum to {evr.sum():.6f}. {n95} components are needed to keep 95% of the variance (the first two keep {np.cumsum(evr)[1]:.1%}).", "",
        "Two-dimensional PCA coordinates of each cluster centroid (centroids from the standardised space, projected on PC1 and PC2):", "",
        md_table(cent_df), "",
        "Limitation of PCA here: it is linear and unsupervised, so it keeps directions of largest variance, which need not be the directions that separate "
        f"the segments, and each component mixes all four behaviours, which makes it hard to explain to the business. With only four features, a 2-D picture also "
        f"throws away {1 - np.cumsum(evr)[1]:.0%} of the variance, so two segments that look close in 2-D may still differ in the dropped components.", "")

# ------------------------------------------------------------------ 3. anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)   # cleaned orders, train + test
NUM5 = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in NUM5:
    orders[c] = orders[c].fillna(orders[c].median())
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = orders["order_id"].isin(truth_ids).to_numpy()
print(f"Cleaned orders {len(orders)}; injected anomalies still present after cleaning: {truth.sum()} of {len(truth_ids)}")
val = orders["order_value_inr"].to_numpy()
res = {"(a) z-score, |z| > 3": zscore_flags(val), "(b) IQR rule (1.5 x IQR)": iqr_flags(val),
       "(c) isolation forest (contamination 0.01)": isolation_forest_flags(orders[NUM5].to_numpy(), 0.01, SEED)}
an_df = pd.DataFrame([{"method": k, **score(v, truth)} for k, v in res.items()])
sens_df = pd.DataFrame([{"contamination": c, **score(isolation_forest_flags(orders[NUM5].to_numpy(), c, SEED), truth)}
                        for c in (0.005, 0.01, 0.02)])
print(an_df.to_string(index=False)); print(sens_df.to_string(index=False))
skew = float(pd.Series(val).skew())
mean_all, sd_all = val.mean(), val.std()
mean_norm, sd_norm = val[~truth].mean(), val[~truth].std()
z_cut = mean_all + 3 * sd_all
min_inj = float(val[truth].min())
best = an_df.loc[an_df["F1"].idxmax()]
_z, _iqr, _if = an_df.iloc[0], an_df.iloc[1], an_df.iloc[2]
an_comment = (f"The IQR rule finds every injected basket (recall {_iqr['recall']:.2f}) but flags {int(_iqr['flagged'] - _iqr['true positives'])} extra orders, "
              "which are genuine large baskets, because the fence sits close to the bulk of a skewed distribution. The isolation forest looks at five features together and "
              f"is slightly less accurate here: at contamination 0.01 it flags the {int(_if['flagged'])} most isolated orders, {int(_if['true positives'])} of them injected, so it misses "
              f"{int(truth.sum() - _if['true positives'])} injected baskets and flags {int(_if['flagged'] - _if['true positives'])} normal ones. "
              "All three do well because the injected baskets (25 to 39 items, INR 14,000 to 40,000) are extreme by construction; real abnormal baskets are rarely this easy to separate.")
sens_comment = ("Contamination acts as a guess of the anomaly rate. At 0.005 the forest flags only half as many orders as there are anomalies, so recall is 0.50; at 0.02 it flags "
                f"twice as many, so precision is 0.50. The setting that works, 0.01, equals the true rate here ({int(truth.sum())} of {len(orders)} orders, "
                f"{truth.sum() / len(orders):.1%}), which an operations team would not know in advance, so this method needs that rate to be estimated or reviewed over time.")
rep.add("## 3. Abnormal baskets: three detectors", "",
        f"Data: the cleaned orders (train + test, {len(orders)} rows), missing numeric values replaced by the median. {int(truth.sum())} of the {len(truth_ids)} injected abnormal baskets "
        "are present in the cleaned orders; scoring is against these ids in `anomaly_truth.csv`. The isolation forest uses "
        f"{', '.join(NUM5)} with `random_state=42`.", "",
        md_table(an_df), "", an_comment, "", "### Sensitivity of the isolation forest to its contamination setting", "", md_table(sens_df), "", sens_comment, "")
assert best["method"].startswith("(a)"), "the deployment paragraph recommends the z-score rule; update it if the table changes"
sk_txt = (f"Deploy the z-score rule (|z| > 3): it flags exactly the {int(_z['flagged'])} injected baskets (precision, recall and F1 all {_z['F1']:.2f}), "
          f"while the IQR rule adds {int(_iqr['flagged'] - _iqr['true positives'])} false alarms and the isolation forest misses {int(truth.sum() - _if['true positives'])}. "
          "A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide themselves. "
          f"Both conditions are present here: order-value skewness is {skew:.1f} and the injected baskets raise the standard deviation from {sd_norm:.0f} to {sd_all:,.0f}. "
          f"The rule still works because its cut-off (INR {z_cut:,.0f}) stays below the smallest injected basket (INR {min_inj:,.0f}). "
          "With milder anomalies it would probably fail, so I would keep monitoring it.")
assert len(sk_txt.split()) <= 120, len(sk_txt.split())
rep.add("### Which method to deploy", "", sk_txt, "")
print(f"Deployment paragraph words: {len(sk_txt.split())}")

# ------------------------------------------------------------------ 4. item-based collaborative filtering
inter = pd.read_csv("data/interactions.csv")
U_PANEL, I_PANEL = 3000, 80
sparsity = 1 - len(inter) / (U_PANEL * I_PANEL)
per_user = len(inter) / inter["user_id"].nunique()
per_item = len(inter) / I_PANEL
tr, te = train_test_split(inter, test_size=0.2, random_state=SEED)
cf = ItemCF(k=10).fit(tr, U_PANEL, I_PANEL)
gm = cf.global_mean
y_true = te["rating"].to_numpy()
rmse_global = float(np.sqrt(np.mean((y_true - gm) ** 2)))
preds = np.array([cf.predict(u, i) for u, i in zip(te["user_id"], te["restaurant_id"])])
rmse_item = float(np.sqrt(np.mean((y_true - preds) ** 2)))
no_hist = int((cf.count[te["user_id"].to_numpy() - 1] == 0).sum())
print(f"Sparsity {sparsity:.4f}; test RMSE global-mean {rmse_global:.4f}, item-based {rmse_item:.4f} ({len(te)} held-out ratings)")

full = ItemCF(k=10).fit(inter, U_PANEL, I_PANEL)          # refit on ALL ratings for the final lists
lists = []
for u in (1, 2, 3):
    top = full.top_n(u, 5)
    lists.append({"user": u, "ratings given": int(full.count[u - 1]), "user mean": round(float(full.user_mean[u - 1]), 3),
                  "top-5 restaurants (predicted rating)": ", ".join(f"{i} ({p:.3f})" for p, i in top)})
    assert not set(i for _, i in top) & set(inter.loc[inter.user_id == u, "restaurant_id"]), "recommended an already-rated restaurant"
    print(f"user {u}: {[i for _, i in top]}")
rep.add("## 4. Item-based collaborative filtering", "",
        md_table(pd.DataFrame([
            ["ratings", len(inter)], ["users in the panel x restaurants", f"{U_PANEL} x {I_PANEL}"], ["users with at least one rating", inter["user_id"].nunique()],
            ["matrix sparsity (1 - ratings / (3,000 x 80))", f"{sparsity:.4f}"],
            ["average ratings per user / per restaurant", f"{per_user:.1f} / {per_item:.0f}"],
        ], columns=["quantity", "value"])), "",
        f"Method: 20% of the ratings held out at random (`train_test_split`, seed 42; {len(te)} held-out ratings, {no_hist} from users with no training rating). "
        "On the 80% training ratings the user-restaurant matrix is mean-centred by each user's own training mean, item-item cosine similarity is computed between the centred "
        "restaurant columns (an unrated entry counts as 0), and a rating for user u and restaurant i is predicted from the (at most) 10 restaurants u rated in training with "
        "positive similarity to i (highest similarity first, ties by smaller restaurant_id): u's mean + sum(sim x centred rating) / sum(|sim|). "
        "Fallbacks: no positive neighbour -> u's mean; user with no training rating -> the global training mean.", "",
        md_table(pd.DataFrame([["(i) global-mean predictor", rmse_global], ["(ii) item-based CF", rmse_item]], columns=["predictor", "test RMSE"])), "",
        f"The item-based predictor is {'lower' if rmse_item < rmse_global else 'NOT lower'} ({rmse_item:.3f} vs {rmse_global:.3f}). "
        f"Reason grounded in the sparsity figure: with {sparsity:.1%} of the matrix empty each user has only about {per_user:.1f} ratings, so a user-based view would be too thin, "
        f"but each restaurant has about {per_item:.0f} ratings, enough co-raters to estimate stable item-item similarities; the item-based model uses those to shift the user's mean "
        "toward the taste group the user's few ratings point to, which the single global mean cannot do.", "",
        "Top-5 recommendations after refitting on all ratings (restaurants the user has not rated anywhere in `interactions.csv`; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):", "",
        md_table(pd.DataFrame(lists)), "",
        "Users with very few ratings have few neighbours, so many candidate restaurants get the same predicted rating and the tie-break rule decides the list. "
        "User 3 shows this: the user rated three restaurants (2, 4 and 2 stars, mean 2.667) and every recommended restaurant has the same single positive-similarity neighbour, "
        "the one rated 4, so each prediction is 2.667 + 1.333 = 4.000. That is the user's rating of that neighbour, not the user's mean, so these five predictions say "
        "little beyond 'similar to the one restaurant this user liked'.", "")
rep.write("reports/partC_customer_intelligence.md")
print("Wrote reports/partC_customer_intelligence.md")
