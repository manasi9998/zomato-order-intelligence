# Part C - Customer segmentation, anomaly detection and restaurant recommendation

All numbers come from `scripts/partC_intelligence.py`.

## 1. K-Means on the four standardised behaviour columns

`StandardScaler` on monthly_orders, avg_order_value_inr, promo_share, late_night_share; `KMeans(n_init=10, random_state=42)`. The Dunn index is computed from its definition (minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster).

| K | within-cluster SS | Dunn index |
|---|---|---|
| 2.0000 | 3587.0425 | 0.1740 |
| 3.0000 | 900.6426 | 0.3342 |
| 4.0000 | 811.7905 | 0.0108 |
| 5.0000 | 741.7513 | 0.0138 |
| 6.0000 | 702.1487 | 0.0282 |
| 7.0000 | 667.2131 | 0.0282 |

Elbow: within-cluster SS falls from 3587 (K=2) to 901 (K=3), a drop of 75%, and then only to 812 at K=4 (10% further), after which the curve flattens, so the elbow is at K=3. The Dunn index agrees: it peaks at K=3 (0.334) and collapses to about 0.01 for K=4 and beyond, meaning that from K=4 on the clusters touch (splitting a compact group puts neighbouring points in different clusters). WCSS alone would always keep falling as K grows; only the pair together points clearly to **K = 3**.

## 2. Segment profiles (K = 3) and PCA

Means of the original (unscaled) features per segment:

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|
| Night-owl high spenders | 338 | 5.0800 | 647.2700 | 0.1500 | 0.4000 | keep enough riders and open kitchens after 11 pm in the cities where these customers live (operations) and offer priority delivery as a paid perk; risk: late-night rider cost is high, so check the margin per order first |
| Light users | 842 | 3.0600 | 280.6200 | 0.1000 | 0.0500 | test a one-time 'order this week' offer, such as free delivery above a low minimum, with the segment split into two groups and orders per month compared after 4 weeks (marketing analytics); risk: at about 3 orders a month per customer the difference is noisy, so use the whole segment |
| High-frequency promo users | 620 | 9.0100 | 421.3100 | 0.4500 | 0.1000 | offer promos only in off-peak hours, when riders are idle (operations); risk: these customers may reduce their orders instead of moving them to the off-peak slot |

The three segments separate on different behaviours, not on one scale: frequency and promo use (the high-frequency promo users order about 9 times a month with a promo share of 45%), basket size and late-night share (the night-owl high spenders), and low activity (the light users, 3 orders a month). The segment sizes (338, 620, 842 customers) are close to the 20%, 35% and 45% mixing proportions that `data/generate_data.py` used to create the customers, so K-Means recovered the hidden groups well. The business names and actions are my reading of those means, not something the algorithm produces, and on real data the groups would overlap far more.

PCA on the same four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000. 3 components are needed to keep 95% of the variance (the first two keep 93.9%).

Two-dimensional PCA coordinates of each cluster centroid (centroids from the standardised space, projected on PC1 and PC2):

| segment | PC1 | PC2 |
|---|---|---|
| Night-owl high spenders | 1.4340 | 2.2305 |
| Light users | -1.5106 | 0.0398 |
| High-frequency promo users | 1.2697 | -1.2700 |

Limitation of PCA here: it is linear and unsupervised, so it keeps directions of largest variance, which need not be the directions that separate the segments, and each component mixes all four behaviours, which makes it hard to explain to the business. With only four features, a 2-D picture also throws away 6% of the variance, so two segments that look close in 2-D may still differ in the dropped components.

## 3. Abnormal baskets: three detectors

Data: the cleaned orders (train + test, 11960 rows), missing numeric values replaced by the median. 120 of the 120 injected abnormal baskets are present in the cleaned orders; scoring is against these ids in `anomaly_truth.csv`. The isolation forest uses items, order_value_inr, distance_km, prep_time_min, rider_load with `random_state=42`.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score, |z| > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The IQR rule finds every injected basket (recall 1.00) but flags 36 extra orders, which are genuine large baskets, because the fence sits close to the bulk of a skewed distribution. The isolation forest looks at five features together and is slightly less accurate here: at contamination 0.01 it flags the 120 most isolated orders, 117 of them injected, so it misses 3 injected baskets and flags 3 normal ones. All three do well because the injected baskets (25 to 39 items, INR 14,000 to 40,000) are extreme by construction; real abnormal baskets are rarely this easy to separate.

### Sensitivity of the isolation forest to its contamination setting

| contamination | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.0050 | 60.0000 | 60.0000 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120.0000 | 117.0000 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240.0000 | 120.0000 | 0.5000 | 1.0000 | 0.6667 |

Contamination acts as a guess of the anomaly rate. At 0.005 the forest flags only half as many orders as there are anomalies, so recall is 0.50; at 0.02 it flags twice as many, so precision is 0.50. The setting that works, 0.01, equals the true rate here (120 of 11960 orders, 1.0%), which an operations team would not know in advance, so this method needs that rate to be estimated or reviewed over time.

### Which method to deploy

Deploy the z-score rule (|z| > 3): it flags exactly the 120 injected baskets (precision, recall and F1 all 1.00), while the IQR rule adds 36 false alarms and the isolation forest misses 3. A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and hide themselves. Both conditions are present here: order-value skewness is 10.5 and the injected baskets raise the standard deviation from 432 to 2,721. The rule still works because its cut-off (INR 9,183) stays below the smallest injected basket (INR 14,264). With milder anomalies it would probably fail, so I would keep monitoring it.

## 4. Item-based collaborative filtering

| quantity | value |
|---|---|
| ratings | 19694 |
| users in the panel x restaurants | 3000 x 80 |
| users with at least one rating | 2996 |
| matrix sparsity (1 - ratings / (3,000 x 80)) | 0.9179 |
| average ratings per user / per restaurant | 6.6 / 246 |

Method: 20% of the ratings held out at random (`train_test_split`, seed 42; 3939 held-out ratings, 10 from users with no training rating). On the 80% training ratings the user-restaurant matrix is mean-centred by each user's own training mean, item-item cosine similarity is computed between the centred restaurant columns (an unrated entry counts as 0), and a rating for user u and restaurant i is predicted from the (at most) 10 restaurants u rated in training with positive similarity to i (highest similarity first, ties by smaller restaurant_id): u's mean + sum(sim x centred rating) / sum(|sim|). Fallbacks: no positive neighbour -> u's mean; user with no training rating -> the global training mean.

| predictor | test RMSE |
|---|---|
| (i) global-mean predictor | 1.1751 |
| (ii) item-based CF | 1.0055 |

The item-based predictor is lower (1.005 vs 1.175). Reason grounded in the sparsity figure: with 91.8% of the matrix empty each user has only about 6.6 ratings, so a user-based view would be too thin, but each restaurant has about 246 ratings, enough co-raters to estimate stable item-item similarities; the item-based model uses those to shift the user's mean toward the taste group the user's few ratings point to, which the single global mean cannot do.

Top-5 recommendations after refitting on all ratings (restaurants the user has not rated anywhere in `interactions.csv`; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user | ratings given | user mean | top-5 restaurants (predicted rating) |
|---|---|---|---|
| 1 | 7 | 2.1430 | 71 (2.469), 58 (2.344), 56 (2.289), 46 (2.282), 6 (2.279) |
| 2 | 6 | 3.0000 | 42 (4.782), 68 (4.724), 10 (4.699), 8 (4.680), 59 (4.645) |
| 3 | 3 | 2.6670 | 1 (4.000), 11 (4.000), 12 (4.000), 13 (4.000), 14 (4.000) |

Users with very few ratings have few neighbours, so many candidate restaurants get the same predicted rating and the tie-break rule decides the list. User 3 shows this: the user rated three restaurants (2, 4 and 2 stars, mean 2.667) and every recommended restaurant has the same single positive-similarity neighbour, the one rated 4, so each prediction is 2.667 + 1.333 = 4.000. That is the user's rating of that neighbour, not the user's mean, so these five predictions say little beyond 'similar to the one restaurant this user liked'.

