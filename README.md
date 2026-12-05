# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a retention and support copilot for a synthetic DTH operator, in four parts:

- **Part A** audits, cleans and stores the data (pandas, SQLite) and answers four SQL questions.
- **Part B** predicts which subscribers will cancel in April 2026, with a leakage check, cross-validated tuning and a cost-based alert threshold.
- **Part C** segments subscribers with K-means, models next-cycle spend with Ridge and Lasso, and ranks revenue at risk.
- **Part D** builds the language-model side around the offline `mock_llm.py`: a reliable client, few-shot ticket classification, validated extraction, a ChromaDB policy assistant and a retention-brief copilot.

All data is synthetic. Every language-model call goes through `mock_llm.py` (no key, no network, no cost). `generate_data.py` and `mock_llm.py` are unmodified.

Versions used : Python 3.12.10, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0 (with torch 2.15.0), joblib 1.6.0. The full list is in `requirements.txt`. Embedding function used in Part D: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` (not the ONNX fallback).

## Reproduce

Python 3.11 or 3.12 is required. Run every command from the repository root.

1. `python -m venv venv`
2. Activate it: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python data_foundation.py` (Part A)
6. `python churn_prediction.py` (Part B)
7. `python segments_spend.py` (Part C)
8. `python client_demo.py` (Part D, task 1: client demonstrations)
9. `python classify_tickets.py` (Part D, task 2: ticket classifier)
10. `python extract_tickets.py` (Part D, task 3: validated extraction)
11. `python rag_eval.py` (Part D, task 4: policy assistant; the first run downloads the embedding model, about 90 MB, one time)
12. `python copilot.py` (Part D, task 5: retention briefs)

`features.py` (shared feature builder), `llm_client.py` and `rag.py` are imported by the scripts above and are not run on their own.

---

## 	Part A
##  Data Foundation: Audit, Clean, Store, Query

No missing value is filled in Audit, Clean, Store and Query. Imputation belongs inside the Part B pipeline, after the split, so that no test row can influence the imputer.

### Audit of the raw tables

Printed by `data_foundation.py` (shape, data types, and missing-value count and percentage for every column):

```
=== subscribers ===
shape: (2415, 17)
subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
dtype: object
                         missing  missing_pct
subscriber_id                  0         0.00
city                           0         0.00
plan_id                        0         0.00
tenure_months                  0         0.00
age                           99         4.10
payment_mode                 116         4.80
auto_renew                     0         0.00
add_on_count                   0         0.00
monthly_recharge_inr           0         0.00
hours_watched_per_week         0         0.00
hd_hours_per_week              0         0.00
sports_hours_per_week          0         0.00
channels_watched               0         0.00
support_calls_90d              0         0.00
closure_request_logged         0         0.00
next_cycle_recharge_inr      516        21.37
churned                        0         0.00

=== recharges ===
shape: (13055, 6)
recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
dtype: object
               missing  missing_pct
recharge_id          0          0.0
subscriber_id        0          0.0
recharge_date        0          0.0
amount_inr           0          0.0
status               0          0.0
channel              0          0.0
```

`amount_inr` is stored as text because some values look like `INR 498`. Other audit figures:

| Check | subscribers.csv | recharges.csv |
|---|---|---|
| Rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct ID | 2,400 subscriber_id | 12,995 recharge_id |
| Blank age / age outside 10–100 | 99 / 6 | |
| Blank payment_mode | 116 | |
| Distinct raw city / auto_renew spellings | 22 / 6 | |
| Distinct raw status spellings | | 6 |
| Blank next_cycle_recharge_inr | 516 | |
| amount_inr not a plain number | | 366 |
| subscriber_id not in subscribers.csv | | 10 |

### Cleaning rules and what each changed

| Rule | Effect |
|---|---|
| Remove exact duplicate subscriber rows | 15 rows removed (2,400 remain) |
| Standardise city to seven cities (trim, ignore case; Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad) | 892 values changed |
| Map auto_renew to Yes / No | 695 values changed |
| Age outside 10–100 becomes missing | 6 values set to missing (104 missing ages remain) |
| Remove exact duplicate recharge rows | 60 rows removed |
| Remove recharges whose subscriber does not exist | 10 rows removed (12,985 remain) |
| Lower-case status | 6 spellings become success / failed / pending |
| Convert amount_inr to numbers; rebuild unconvertible ones as the subscriber's monthly_recharge_inr | 364 amounts rebuilt |
| Parse recharge_date as a date | all rows |

Results after cleaning: cities Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned subscribers (21.42%); recharge status success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.

The clean tables are saved as `data/clean/subscribers.csv`, `recharges.csv` and `plans.csv` (copied unchanged), and loaded into `data/tataplay.db` (tables subscribers, recharges, plans). The four queries are in `sql/queries.sql` and are run from `data_foundation.py`.

### Q1 — revenue by plan (successful recharges)

| plan_name | revenue (INR) | avg_amount (INR) | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with a pandas groupby: Premium sum 1,471,199, mean 860.35.

### Q2 — subscribers who never successfully recharged

76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN only keeps subscribers that have a matching successful recharge, so these 76 would drop out of the result without any error or warning. The LEFT JOIN keeps them with NULL on the recharge side, and the `IS NULL` test isolates them (the success condition sits in the `ON` clause, not in `WHERE`).

### Q3 — ranking within a city

Subscribers with `RANK() = 1` per city:

| City | Subscribers with rank 1 |
|---|---|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`ROW_NUMBER() = 1` is exactly one subscriber in every city. First four Kolkata rows:

```
  subscriber_id     city   total  rnk  dense_rnk  row_num
        TP00074  Kolkata  6876.0    1          1        1
        TP00917  Kolkata  6876.0    1          1        2
        TP00143  Kolkata  6582.0    3          2        3
        TP01355  Kolkata  6582.0    3          2        4
```

For "the top spender per city" I would use `ROW_NUMBER()`, because it returns exactly one row per city, while `RANK()` and `DENSE_RANK()` return every tied subscriber and give a longer list (for example both Kolkata subscribers with INR 6,876).

### Q4 — running total for TP00010

```
  recharge_id recharge_date  amount_inr  running_total
      R000053    2025-10-15       498.0          498.0
      R000055    2025-12-15       498.0          996.0
      R000056    2026-01-15       498.0         1494.0
      R000057    2026-02-15       498.0         1992.0
      R000058    2026-03-13       498.0         2490.0
```

5 rows; the running total ends at INR 2,490.

---

## Part B
## Churn Prediction

### 1. Framing

| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before they cancel in April 2026 |
| Who acts and what differently | The retention desk contacts predicted churners with an offer instead of waiting for closure requests |
| Target column | `churned` |
| Number, category or absent | A category (binary: 1 = cancelled in April 2026, 0 = stayed) |
| Cost of a wrong prediction | Missing a subscriber who then leaves: INR 1,200. Offering a deal to a subscriber who would have stayed: INR 300 |

Class balance: 514 churners of 2,400 subscribers (21.42%).

### 2. Modelling table, split and leakage

Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew). `n_success_6m`, `n_failed_6m` and `recency_days` are computed from the clean recharges as of 2026-03-31 in `features.py` (a subscriber with no recharge rows gets 0 for both counts). `recency_days` is missing for 76 subscribers.

Split: `train_test_split` with 20% held out as test (stratified, random_state=42), then 25% of the rest as validation (stratified, random_state=42).

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits the preprocessing and the models, the validation set compares models and chooses the alert threshold, and the test set may be used only once, after every choice is fixed, for the final evaluation.

**Leakage.** `closure_request_logged` (recorded while the subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle completes) do not exist at prediction time, so they are excluded from every model. Experiment (RandomForest, 100 trees, random_state=42, validation set; `closure_request_logged` treated as categorical, `next_cycle_recharge_inr` as numeric with its blanks left missing for the pipeline's median imputer):

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky score cannot be shipped because the two columns are only filled in after the subscriber has already left or after the next cycle, so at prediction time they are empty and the model would have nothing to work with. The model has effectively been shown the answer, so its score says nothing about how well it predicts the future.

### 3. Preprocessing (fit on training rows only)

One `ColumnTransformer`: numeric columns get a median imputer then `StandardScaler`; categorical columns get a most-frequent imputer then `OneHotEncoder(handle_unknown="ignore")`. Every model is a `Pipeline` containing it.

- Output columns: 31
- Median age learned by the imputer: 38.0
- Mean tenure_months learned by the scaler: 22.65, against 22.46 for the full data. They differ because the scaler sees only the 1,440 training rows, while the full-data mean also includes the validation and test rows.
- Missing values after the transform: none (checked in code).

### 4. Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | F1 (churn) |
|---|---|---|---|---|
| Majority class ("stays") | 0.785 | n/a | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | Training accuracy | Validation F1 |
|---|---|---|
| Unrestricted decision tree | 1.000 | 0.459 |
| Random forest (100 trees, defaults) | 1.000 | 0.514 |

Decision-tree depth sweep:

| max_depth | Training accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps climbing while validation F1 peaks at depth 6 and then falls, so the widening gap shows the tree is memorising training rows instead of learning patterns that carry over. A greedy tree overfits because it always takes the split that best fits the training data at that moment, and with enough depth it keeps splitting until it isolates individual rows, including noise.

### 5. Tuning with cross-validation (training rows only)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(scoring="f1")`.

| Model | Grid | Combinations / fits | Best parameters | CV F1 mean | CV F1 std |
|---|---|---|---|---|---|
| Logistic regression | C in {0.01, 0.1, 1, 10, 100} | 5 / 25 | C = 100 | 0.507 | 0.035 |
| Random forest | n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} | 45 / 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Logistic regression mean CV F1 by C: 0.01 gives 0.415, 0.1 gives 0.500, 1 gives 0.503, 10 gives 0.505 and 100 gives 0.507 (every C of 0.1 or more is within 0.01 of the best).

Logistic regression is the more consistent model (std 0.035 against 0.061). That matters because a model whose score swings between folds is less predictable, so its validation or test result is more likely to be a lucky or unlucky draw.

### 6. Alert threshold by cost, then one test evaluation

Cost of a threshold = 1,200 x missed churners + 300 x needless offers, evaluated for thresholds 0.10 to 0.90 in steps of 0.05 on the **validation** set only:

| Threshold | Random forest cost (INR) | Logistic regression cost (INR) |
|---|---|---|
| 0.10 | 76,800 | 65,400 |
| 0.15 | 63,600 | 61,200 |
| 0.20 | 55,800 | 56,400 |
| 0.25 | 54,300 | 60,600 |
| 0.30 | 53,100 | 61,500 |
| 0.35 | 58,800 | 62,400 |
| 0.40 | 58,200 | 63,900 |
| 0.45 | 66,000 | 66,600 |
| 0.50 | 75,600 | 72,300 |
| 0.55 | 89,700 | 75,300 |
| 0.60 | 100,500 | 79,500 |
| 0.65 | 107,100 | 80,400 |
| 0.70 | 109,200 | 85,800 |
| 0.75 | 118,800 | 88,500 |
| 0.80 | 122,400 | 91,800 |
| 0.85 | 122,400 | 98,400 |
| 0.90 | 123,600 | 109,200 |

| Model | Cheapest validation threshold | Validation cost (INR) |
|---|---|---|
| Random forest | 0.30 | 53,100 |
| Logistic regression | 0.20 | 56,400 |

Only now, with both thresholds fixed from the validation curves, the test set was used once:

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Random forest (threshold 0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression (threshold 0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

Reference policies on the test set: no action costs INR 123,600 (1,200 x 103 churners); offering everybody costs INR 113,100 (300 x 377 stayers).

**Selected model: random forest.** I selected the random forest because it had the lowest validation cost (INR 53,100 at threshold 0.30, against INR 56,400 for logistic regression at 0.20), and the choice was made before the test set was opened. The validation cost curves are fairly flat, so the gap between the two models is small, and logistic regression happened to do slightly better on the test set (INR 51,000 against INR 54,900). Logistic regression is easier to explain to the retention desk because every feature has a coefficient with a sign and a size, while the forest can only be summarised through feature importances. I still follow the validation result, because a choice made on the test result would stop the test set from being an unbiased final check. On the test set the forest costs INR 54,900 (44% of the no-action cost, bar 74,160), with recall 0.718 (bar 0.55) and F1 0.607 (bar 0.50).

### 7. Explain, persist and score

Top five random-forest features:

| Feature | Importance |
|---|---|
| support_calls_90d | 0.196 |
| recency_days | 0.091 |
| tenure_months | 0.082 |
| n_success_6m | 0.079 |
| hd_hours_per_week | 0.067 |

Logistic regression coefficients (standardised features):

| Feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.07 | Subscribers who call support often are more likely to leave, so a rising call count is an early warning |
| tenure_months | -0.51 | Newer subscribers churn more, so the first months are the risky period |
| n_failed_6m | +0.21 | Repeated failed payments raise churn risk, so fixing payment failures is a retention lever |

The selected pipeline is saved to `outputs/churn_model.joblib`; reloading it with `joblib.load` reproduces the original test predictions exactly. `outputs/test_scores.csv` has 480 rows with the columns subscriber_id, churn_probability and churned.

**No test row leaked.** No imputer, scaler, encoder or threshold search saw test rows. Order of use:

| Order | Set | Used for |
|---|---|---|
| 1 | Train (1,440) | Fitting the preprocessing, the models and the grid searches |
| 2 | Validation (480) | Comparing models, the depth sweep and choosing the cost-based threshold |
| 3 | Test (480) | Used once, after the thresholds were fixed, for the final evaluation and `test_scores.csv` |

---

## Part C
## Segments, Spend Model and Revenue at Risk

### 1. K-means (standardised tenure_months, hours_watched_per_week and monthly_recharge_inr; all 2,400 subscribers)

KMeans(n_clusters=K, n_init=10, random_state=42):

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

**Elbow reading and choice of K = 4.** Inertia falls steeply from K=2 to K=3 and then by smaller steps (about 619 from K=3 to K=4, 413 to K=5 and 279 to K=6), so the curve bends gradually and flattens from about K=4 to K=5 rather than showing one sharp elbow. The silhouette scores for K=3, 4 and 5 are almost identical (0.346, 0.340 and 0.343), so they cannot separate the three candidates. I therefore chose K=4 for business interpretability: it gives four clearly different groups the retention desk can act on, including a 784-subscriber At-Risk group of new subscribers (mean tenure 6.3 months, churn 33%) and a 480-subscriber Premium group (mean recharge INR 942, churn 11%), while K=3 would mix new and established subscribers in the same group and K=5 splits the base further without a clearly different action.

K=8 always has lower inertia than K=2 because every added centroid moves points closer to their cluster centre, so inertia falls with every extra cluster (it would reach zero when K equals the number of subscribers). K=2 has the best silhouette because the data has one coarse split, and the silhouette rewards a few well-separated groups. Neither fact picks K on its own, so the elbow, the silhouette and the business meaning of the segments have to be combined.

### 2. Segments (K = 4)

Cluster numbers are only labels with no order. The `churned` label is used only to describe the segments, never to build them.

| Cluster | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Name |
|---|---|---|---|---|---|---|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22% | Budget Regulars |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13% | Family Mainstream |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 11% | Premium |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 33% | At-Risk |

Premium is the segment with the highest mean monthly recharge (cluster 2) and At-Risk is the segment with the highest churn rate (cluster 3).

| Segment | Business meaning | Recommended action |
|---|---|---|
| Premium | Long-tenure, heavy viewers on the top plans; highest spend and lowest churn | Protect them with loyalty perks and priority support, and watch the few who show risk, because they carry the most revenue |
| At-Risk | New subscribers (about 6 months), moderate viewing, one in three leaves | Onboarding call, auto-renew set-up and an early retention offer |
| Family Mainstream | Established households with steady viewing on mid-priced plans | Offer HD upgrades and add-on packs, and keep service quality high |
| Budget Regulars | Established but low-viewing, low-priced subscribers with above-average churn | Light-touch engagement, content suggestions to raise usage, and price-friendly offers |

**New subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520): scaled with the fitted `StandardScaler`, then the Euclidean distance to every centroid in scaled space:

| Cluster | Segment | Distance |
|---|---|---|
| 0 | Budget Regulars | 1.708 |
| 1 | Family Mainstream | 2.094 |
| 2 | Premium | 3.117 |
| 3 | At-Risk | 0.153 |

The nearest centroid is cluster 3 (At-Risk) at distance 0.153 (the next nearest is 1.708), and `kmeans.predict` agrees. `outputs/segments.csv` has 2,400 rows with the columns subscriber_id, segment_id and segment_name.

### 3. Collinearity, and a spend model with Ridge and Lasso

Correlation matrix:

| | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours and HD 0.979, hours and sports 0.947, hours and channels 0.938, HD and sports 0.927, HD and channels 0.921 (sports and channels, 0.891, is below the line).

Spend model: only subscribers with churned = 0, predicting `next_cycle_recharge_inr` from monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched and support_calls_90d. `train_test_split(test_size=0.2, random_state=42)` gives 1,508 train and 378 test rows. Each model is a `StandardScaler` followed by the estimator; alpha for Ridge and Lasso is chosen by `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows.

| Model | Best alpha | CV R2 | Test R2 | MAE | RMSE |
|---|---|---|---|---|---|
| LinearRegression | n/a | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

The three models score the same because next-cycle spend is almost a straight-line function of the recharge amount and of HD and sports hours, so there is little for regularisation to improve.

Lasso coefficients (on standardised data):

| Feature | Coefficient |
|---|---|
| monthly_recharge_inr | 269.600 |
| tenure_months | 0.000 |
| hours_watched_per_week | 0.000 |
| hd_hours_per_week | 30.980 |
| sports_hours_per_week | 23.867 |
| channels_watched | 0.000 |
| support_calls_90d | -0.931 |

Exactly zero: tenure_months, hours_watched_per_week and channels_watched. Correlated features such as hours, channels and HD hours carry almost the same information, so keeping all of them adds little. Lasso's L1 penalty makes it cheaper to keep one of them and shrink the redundant ones to exactly zero.

**Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4); the coefficient of hours_watched_per_week (on standardised data) is refitted for a `StandardScaler` + `LinearRegression` pipeline and for a `StandardScaler` + `Ridge(alpha=30)` pipeline. The standard deviation convention is the population standard deviation (`np.std`, ddof = 0).

| Model | Standard deviation of the coefficient |
|---|---|
| LinearRegression | 1.95 |
| Ridge (alpha = 30) | 0.90 |

The Ridge coefficient moves much less between subsamples. When features are strongly correlated, an individual coefficient from plain linear regression should not be trusted or interpreted, because it can swing a lot with small changes in the data even though the predictions stay accurate.

### 4. Revenue at risk

For the 480 test subscribers, the next-cycle recharge is predicted with the best Ridge pipeline (for every test subscriber, including those who left) and `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`. The top 15 are in `outputs/retention_priority.csv`:

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.82 | 973.55 | 796.00 | Premium | 1 |
| TP02346 | 0.73 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.58 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.53 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.70 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.58 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.69 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.65 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.66 | 784.09 | 515.33 | Family Mainstream | 1 |
| TP02317 | 0.44 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.37 | 1320.75 | 483.71 | Premium | 0 |
| TP01015 | 0.40 | 1195.13 | 480.60 | Premium | 0 |
| TP00834 | 0.65 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.44 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.75 | 621.59 | 463.35 | Family Mainstream | 1 |

Sum of revenue at risk: INR 8,717. 12 of the 15 actually churned (the base rate is 21%). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

---

## Part D
## Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and `Content-Type` headers, sends the payload (model `openai/gpt-4o-mini`) to `mock_llm.post`, and returns the text only on status 200. It retries on 429 only, at most 3 retries, waiting 0.05 x 2^n seconds before retry number n (n = 0, 1, 2). It raises a clear `LLMError` without retrying for 400, 401 and 404, and logs a warning when `finish_reason` is "length". Every function has a docstring.

**Live mode.** Setting the environment variable `LLM_MODE=live` makes the same function call `requests.post` against the real URL, with the key read from the environment variable `OPENROUTER_API_KEY`. In PowerShell: `$env:LLM_MODE = "live"` and `$env:OPENROUTER_API_KEY = "your key"`. The code contains no key; a key belongs only in the environment or in a `.env` file, which is listed in `.gitignore` and never committed. No live call is made when the project is run as described above.

Demonstrations (`client_demo.py`, with `mock_llm.reset()` before each):

| Demonstration | Result |
|---|---|
| (a) No Authorization header / wrong URL | 401 / 404 |
| (b) `max_tokens=3` | `finish_reason` = "length" (text: "I am") |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) Same question after "My name is Asha." and an assistant reply in the same list | "Your name is Asha." The model has no memory, so the history must be sent every time |
| (d) 30 simple calls after a reset | 3 rate-limited responses recovered; 33 calls to `post` in total |

### 2. Prompt design and few-shot classification

Chain: `ChatPromptTemplate.from_messages(...) | llm_step | StrOutputParser()`, where `llm_step` is a plain function that converts the prompt value with `.to_messages()` and calls `call_llm`. It was run on the 146 readable tickets (the four "..." tickets dropped), with `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak: `TICKET CLASSIFIER. Classify the ticket.` | 0 of 146 | 0 | 0.00% | 18 |
| Strong zero-shot (role, task, the four labels, "only the label", no new labels) | 146 | 123 | 84.25% | 18 |
| Few-shot (strong prompt plus the 13 examples as `Ticket:` / `Label:` lines) | 146 | 142 | 97.26% | 18 |

Output: `outputs/ticket_classification.csv` (ticket_id, true_category, zero_shot, few_shot).

The four tickets few-shot still gets wrong:

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

What they have in common: each mentions two intents. Fix: add few-shot examples of mixed-intent tickets labelled by the first, main intent, and tell the model to choose the action the customer is asking for. If the desk needs both topics, change the output to a primary label plus an optional secondary one.

Chain-of-thought prompting is worth its extra tokens when the answer needs several reasoning steps or weighing conditions, such as calculations or applying a multi-rule policy, because the written steps raise accuracy there. It is not needed here because this is a single-step, four-label decision and few-shot examples already reach 97%, so the extra tokens would add cost without fixing the real problem, which is mixed-intent wording.

### 3. Validated structured extraction

`TicketRecord` (Pydantic): `subscriber_id` (optional string), `category` (billing, signal, plan_change, cancellation, other), `urgency` (integer, 1 to 5) and `wants_refund` (boolean).

| Hand-made input | What Pydantic does |
|---|---|
| `urgency="3"` | Converted to the integer 3 |
| `urgency=9` | ValidationError: field `urgency`, error type `less_than_equal` |
| `category="refund"` | ValidationError: field `category`, error type `literal_error` |

The chain is `prompt | llm_step | PydanticOutputParser`, with the system message starting `TICKET EXTRACTOR` and embedding `parser.get_format_instructions()` through `partial`, and the human message exactly the ticket text. On a parse failure the run retries up to 2 times, appending the bad reply as an assistant message and a user message starting `VALIDATION ERROR:` with the error text. A ticket that still fails is recorded as `manual_review` and the run carries on. All 150 tickets are processed in file order after `mock_llm.reset()`. Output: `outputs/ticket_extractions.jsonl` (one line per ticket: ticket_id, status, attempts, record).

| Outcome | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four "..." tickets) | 4 |
| First-attempt failures in total | 32 |
| Reply not valid JSON: chatty prose | 12 |
| Reply not valid JSON: unreadable ticket | 4 |
| Valid JSON but schema broken: urgency 7 | 6 |
| Valid JSON but schema broken: category outside the list | 10 |
| Rate-limited responses recovered | 23 |
| Among the 146 valid records: wants_refund true | 31 |
| Among the 146 valid records: null subscriber_id | 75 |

In production, a `manual_review` ticket is never auto-processed or guessed. It goes to a human review queue with its ticket ID and original text, the failure is logged, and an alert fires if the manual-review rate rises above a set level, which would point to a prompt or model problem. The pipeline carries on with the other tickets.

### 4. Retrieval-augmented policy assistant (`rag.py`, `rag_eval.py`)

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks every 340 characters, using a start position only while `start + overlap < len(text)`. 13 chunks in total:

| Policy file | Chunks |
|---|---|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

**(b) Store.** In-memory `chromadb.Client()`, cosine distance set explicitly (`hnsw:space` = cosine), similarity reported as 1 minus distance, `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")`, unique chunk ids and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.

**(c) Retrieval evaluation (16 questions of `policy_eval.csv`)**

| Measure | Result |
|---|---|
| Correct file in the top 3 (12 answerable questions) | 12 of 12 |
| Top-1 file correct | 12 of 12 |
| Answerable top-1 similarity | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarity | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 of 12 |

| Unanswerable question | Top-1 similarity |
|---|---|
| Who won the cricket world cup final? | 0.069 |
| Give me a recipe for paneer butter masala. | -0.047 |
| Does the company offer a student discount? | 0.295 |
| Is international roaming available on the mobile app? | 0.304 |

Meaning-based search beats keyword matching here because embeddings place sentences with the same meaning close together even when the wording differs ("top-up money deducted" against "recharge amount debited"), while keyword counting only works if the question reuses the policy's exact words. The questions were deliberately paraphrased, so some of them share more words with the wrong file. The unanswerable question that comes closest to being mistaken for an answerable one is the international roaming question (0.304), because it asks about a service the company might plausibly offer and shares ideas such as the app and availability with the policy text, while the cricket and recipe questions are obviously off-topic.

**(d) Calibration and grounding.** Rejection threshold 0.319, the midpoint between the lowest answerable similarity (0.334) and the highest unanswerable similarity (0.304). The margin is thin: the window between the two ranges is only 0.030 wide, so a different embedding build could move a borderline question, and a flipped result should be reported rather than hidden. On this build nothing flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below the threshold; otherwise it sends a `POLICY ASSISTANT` system message (answer using only the context below, otherwise say there is not enough information) and a user message of the form `CONTEXT:` (three chunks, each preceded by its file name in square brackets) then `QUESTION:`.

| Prompt | Result |
|---|---|
| Grounded (with threshold) | 12 of 12 answers contain the expected fact; 4 of 4 unanswerable questions get the fallback sentence |
| Ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold) | Every question gets the same confident invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

Output: `outputs/rag_eval.csv` (question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer, ungrounded_answer).

**(e) Chunk size matters.**

| Setting | Chunks | Expected fact in the top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| size 400, overlap 60 | 13 | 12 of 12 | 12 of 12 |
| size 200, overlap 30 | 25 | 11 of 12 | 8 of 12 (also 8 of 12 with the 0.319 threshold applied) |

With 200-character chunks a rule and the words that support it are often cut into different pieces, so the retrieved text no longer holds the whole fact. Three small chunks also cover about half as much text as three large ones, so fewer relevant sentences reach the model.

### 5. Retention Copilot (`copilot.py`)

For each of the 15 subscribers in `outputs/retention_priority.csv`, `build_brief(subscriber_id)`:

1. reads tenure_months and the failed-recharge count from SQLite with SQL, and builds the full feature row with the same `features.py` function used in Part B (counts computed from recharges as of 2026-03-31, NULL sums as 0, missing values converted to NaN);
2. takes `churn_probability` from the file (which came from the model saved in Part B), re-scores the subscriber with `outputs/churn_model.joblib` and asserts that the two agree to 4 decimals, then derives the risk band (High at 0.40 or above, Medium at 0.20 or above, otherwise Low);
3. reads the segment name from `outputs/segments.csv`;
4. retrieves the top 3 policy chunks for the query "retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges";
5. calls the model with a `RETENTION BRIEF` system message (reply with one JSON object only, use only the policy context) and a user message of the form `FACTS:` (subscriber_id, risk_band, tenure_months, failed_recharges_6m, segment) then `POLICY CONTEXT:` (the three chunks, each preceded by its file name in square brackets), with tenure and failed recharges written as integers;
6. validates the reply with the Pydantic model `RetentionBrief` (parse-and-retry as in task 3) plus consistency checks: the returned subscriber_id and risk_band must equal the ones sent, and policy_source must be the name of a real policy file.

Output: `outputs/retention_briefs.jsonl` (one line per subscriber with the facts and the validated brief).

**Results:** 15 of 15 briefs are valid and consistent (1 rate-limited response recovered).

| Risk band | Subscribers |
|---|---|
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Recommended action | Briefs |
|---|---|
| Offer an auto-renew setup call and a 7 day grace extension | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges | 4 |
| Offer a free add-on pack for 2 months | 6 |
| No retention offer applies; keep monitoring the account | 1 |

Rule verified from the policy text (`retention_offers_policy.txt`): a High subscriber with 3 or more failed recharges gets the auto-renew setup call and grace extension; otherwise a High subscriber with tenure of 12 months or more gets the 15 percent loyalty discount; otherwise a High subscriber gets the free add-on pack for 2 months; Medium and Low subscribers get no offer. The "rule-expected == actual" column below is True when the brief's action equals the action the rule prescribes.

```
subscriber  band    tenure failed  rule-expected == actual  source
TP00798     High       13      3  True                    retention_offers_policy.txt
TP02346     High       52      4  True                    retention_offers_policy.txt
TP02228     High       22      1  True                    retention_offers_policy.txt
TP00923     High       46      1  True                    retention_offers_policy.txt
TP00986     High        0      0  True                    retention_offers_policy.txt
TP00453     High        6      1  True                    retention_offers_policy.txt
TP00061     High        0      0  True                    retention_offers_policy.txt
TP01620     High        5      1  True                    retention_offers_policy.txt
TP00188     High       38      3  True                    retention_offers_policy.txt
TP02317     High       34      2  True                    retention_offers_policy.txt
TP01548     Medium     34      2  True                    retention_offers_policy.txt
TP01015     High       16      2  True                    retention_offers_policy.txt
TP00834     High       10      2  True                    retention_offers_policy.txt
TP00447     High        1      0  True                    retention_offers_policy.txt
TP02113     High       50      3  True                    retention_offers_policy.txt
```

TP01015 has a churn probability of about 0.40, right on the High cut-off; on this build it is High, so the counts above (14 High, 1 Medium) follow my own probabilities and the rule. Every brief carries `retention_offers_policy.txt` as its source.

---

## Limitations and Next Steps

1. **Synthetic data.** Real subscriber behaviour is messier, and the strong signals in this data (support calls, tenure, payment failures) were built into the generator, so the scores here are optimistic.
2. **A single time window.** Features cover October 2025 to March 2026 and churn is measured in April 2026 only, so there is no check on how the model holds up over time or across seasons.
3. **A deterministic mock instead of a real model.** The classification, extraction and brief results come from `mock_llm.py`, so they show the pipeline design and validation, not the accuracy, formatting slips, latency or cost of a real model.
4. **The priority list uses test-set subscribers.** Their outcomes are already known, so the list illustrates the method and is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The window between the lowest answerable and the highest unanswerable similarity is only 0.030 wide, and the roaming question sits just under the threshold, so another embedding build could flip it. The retrieval evaluation set has only 16 questions.
6. **A close model choice.** The random forest and logistic regression differ little in validation cost and the cost curves are flat, so the choice between them is not strongly supported.

**Next steps:** run a live model through the `LLM_MODE=live` switch and compare it with the mock; validate on a later time window; build a larger retrieval evaluation set and calibrate the threshold with more unanswerable questions; check probability calibration; and monitor the manual-review rate and the share of High-risk subscribers in production.
