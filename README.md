# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a retention and support copilot for a synthetic DTH operator, in four parts:

- **Part A** audits, cleans and stores the data (pandas, SQLite) and answers four SQL questions.
- **Part B** predicts which subscribers will cancel in April 2026, with a leakage check, cross-validated tuning and a cost-based alert threshold.
- **Part C** segments subscribers with K-means, models next-cycle spend with Ridge and Lasso, and ranks revenue at risk.
- **Part D** builds the language-model side around the offline `mock_llm.py`: a reliable client, few-shot ticket classification, validated extraction, a ChromaDB policy assistant and a retention-brief copilot.

All data is synthetic. Every language-model call goes through `mock_llm.py` (no key, no network). `generate_data.py` and `mock_llm.py` are unmodified.

Versions used (as pinned in the brief): Python 3.12.10, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0. Embedding function used in Part D: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` (not the ONNX fallback).

## Reproduce

Run from the repository root (Windows PowerShell shown; on Mac/Linux use `source venv/bin/activate`).

1. `py -3.12 -m venv venv`
2. `venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python data_foundation.py` (Part A)
6. `python churn_prediction.py` (Part B)
7. `python segments_spend.py` (Part C)
8. `python client_demo.py` (Part D, client demonstrations)
9. `python classify_tickets.py` (Part D, classifier)
10. `python extract_tickets.py` (Part D, extraction)
11. `python rag_eval.py` (Part D, retrieval)
12. `python copilot.py` (Part D, retention briefs)

`features.py` (shared feature builder), `llm_client.py` and `rag.py` are imported by the scripts above and are not run on their own. The first run of step 11 downloads the embedding model (about 90 MB, one time).

---

## Part A

No missing value is filled in Part A. Imputation belongs inside the Part B pipeline, after the split, so that no test row can influence the imputer.

### Audit of the raw tables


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

Audit checks passed

duplicate subscriber rows removed: 15
city values changed: 892
auto_renew values changed: 695
ages set to missing: 6
churn rate: 21.42%
Subscriber cleaning checks passed

duplicate recharge rows removed: 60
orphan recharge rows removed: 10
amounts rebuilt: 364
Recharge cleaning checks passed

--- Q1 revenue by plan ---
      plan_name    revenue   avg_amount  subscribers
0       Premium  1471199.0   860.350292          339
1      Standard  1323622.0   492.602159          559
2   Standard HD  1283471.0   645.609155          407
3  Premium Plus  1262398.0  1075.296422          228
4         Basic   782554.0   326.608514          493
5    Basic Lite   334329.0   224.834566          298
pandas check (Premium):
                 sum        mean
plan_name                       
Premium    1471199.0  860.350292

--- Q2 never successfully recharged ---
76 subscribers; 68 with tenure 0

--- Q3 rank-1 counts per city ---
city
Bengaluru    10
Chennai      10
Delhi         5
Hyderabad     5
Kolkata       2
Mumbai        6
Pune          4
dtype: int64
ROW_NUMBER = 1 per city: {'Bengaluru': 1, 'Chennai': 1, 'Delhi': 1, 'Hyderabad': 1, 'Kolkata': 1, 'Mumbai': 1, 'Pune': 1}

Kolkata first four rows:
     subscriber_id     city   total  rnk  dense_rnk  row_num
1425       TP00074  Kolkata  6876.0    1          1        1
1426       TP00917  Kolkata  6876.0    1          1        2
1427       TP00143  Kolkata  6582.0    3          2        3
1428       TP01355  Kolkata  6582.0    3          2        4

--- Q4 running total TP00010 ---
  recharge_id recharge_date  amount_inr  running_total
0     R000053    2025-10-15       498.0          498.0
1     R000055    2025-12-15       498.0          996.0
2     R000056    2026-01-15       498.0         1494.0
3     R000057    2026-02-15       498.0         1992.0
4     R000058    2026-03-13       498.0         2490.0


| Check | subscribers.csv | recharges.csv |
|---|---|---|
| Rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct ID | 2,400 subscriber_id | 12,995 recharge_id |
| Blank age / impossible age (outside 10–100) | 99 / 6 | |
| Blank payment_mode | 116 | |
| Distinct raw city / auto_renew / status spellings | 22 / 6 / | 6 (status) |
| Blank next_cycle_recharge_inr | 516 | |
| amount_inr not a plain number | | 366 |
| subscriber_id not in subscribers.csv | | 10 |

### Cleaning rules and what each changed

| Rule | Effect |
|---|---|
| Remove exact duplicate subscriber rows | 15 rows removed (2,400 remain) |
| Standardise city to seven cities (trim, ignore case, map Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd) | <<PASTE: "city values changed" count>> values |
| Map auto_renew to Yes / No | <<PASTE: "auto_renew values changed" count>> values |
| Age outside 10–100 becomes missing | 6 values (104 missing age remain) |
| Remove exact duplicate recharge rows | 60 rows removed |
| Remove recharges whose subscriber does not exist | 10 rows removed (12,985 remain) |
| Lower-case status | 6 spellings become success / failed / pending |
| Convert amount_inr to numbers; rebuild unconvertible ones as the subscriber's monthly_recharge_inr | 364 amounts rebuilt |
| Parse recharge_date as a date | all rows |

Results: cities Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned subscribers (21.42%); recharge status success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.

The clean tables are saved as `data/clean/subscribers.csv`, `recharges.csv` and `plans.csv` (copied unchanged), and loaded into `data/tataplay.db` (tables subscribers, recharges, plans). The four queries are in `sql/queries.sql`.

### Q1 — revenue by plan (successful recharges)

<<PASTE: the printed Q1 table (plan_name, revenue, avg_amount, subscribers)>>

Confirmed with a pandas groupby: Premium revenue 1,471,199, mean 860.35.

### Q2 — subscribers who never successfully recharged

76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN only keeps subscribers that have a matching successful recharge, so these 76 would drop out of the result without any error or warning. The LEFT JOIN keeps them with NULL on the recharge side, and the `IS NULL` test isolates them (the success condition sits in the `ON` clause, not in `WHERE`).

### Q3 — ranking within a city

<<PASTE: count of RANK() = 1 per city, and the first four Kolkata rows>>

`ROW_NUMBER() = 1` is exactly one subscriber per city. For "the top spender per city" I would use `ROW_NUMBER()`, because it returns exactly one row per city, while `RANK()` and `DENSE_RANK()` return every tied subscriber and give a longer list.

### Q4 — running total for TP00010

5 rows; the running total ends at INR 2,490 (498 per recharge: 498, 996, 1,494, 1,992, 2,490).

---

## Part B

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

Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew). `n_success_6m`, `n_failed_6m` and `recency_days` are computed from the clean recharges as of 2026-03-31 in `features.py` (no recharge rows gives 0 for both counts). `recency_days` is missing for 76 subscribers.

Split: `train_test_split` with 20% test (stratified, random_state=42), then 25% of the rest as validation.

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits the preprocessing and the models, the validation set compares models and chooses the alert threshold, and the test set may be used only once, after every choice is fixed, for the final evaluation.

**Leakage.** `closure_request_logged` (recorded while the subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle completes) do not exist at prediction time, so they are excluded from every model. Experiment (RandomForest, 100 trees, random_state=42, validation set, blanks left missing for the pipeline's median imputer):

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky score cannot be shipped because the two columns are only filled in after the subscriber has already left or after the next cycle, so at prediction time they are empty and the model would have nothing to work with. The model has effectively been shown the answer, and its score says nothing about how well it predicts the future.

### 3. Preprocessing (fit on training rows only)

One `ColumnTransformer`: numeric columns get a median imputer then `StandardScaler`; categorical columns get a most-frequent imputer then `OneHotEncoder(handle_unknown="ignore")`. Every model is a `Pipeline` containing it.

- Output columns: 31
- Median age learned by the imputer: 38.0
- Mean tenure_months learned by the scaler: 22.65, against 22.46 for the full data. They differ because the scaler sees only the 1,440 training rows, while the full-data mean also includes validation and test rows.
- Missing values after the transform: none (checked in code).

### 4. Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | F1 (churn) | Train accuracy |
|---|---|---|---|---|---|
| Majority class ("stays") | 0.785 | | | 0.000 | |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 | |
| Unrestricted decision tree | | | | 0.459 | 1.000 |
| Random forest (100 trees) | | | | 0.514 | 1.000 |

Decision-tree depth sweep:

| max_depth | Train accuracy | Validation F1 |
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

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| Model | Grid | Combinations / fits | Best parameters | CV F1 mean | CV F1 std |
|---|---|---|---|---|---|
| Logistic regression | C in {0.01, 0.1, 1, 10, 100} | 5 / 25 | C = 100 | 0.507 | 0.035 |
| Random forest | n_estimators {50, 100, 150} × max_depth {3, 4, 5, 6, 8} × max_features {3, 4, 5} | 45 / 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Logistic regression mean CV F1 by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507 (every C of 0.1 or more is within 0.01 of the best).

Logistic regression is the more consistent model (std 0.035 against 0.061). That matters because a model whose score swings between folds is less predictable, so its validation or test result is more likely to be a lucky or unlucky draw.

### 6. Alert threshold by cost, then one test evaluation

Cost of a threshold = 1,200 × missed churners + 300 × needless offers, evaluated for thresholds 0.10 to 0.90 in steps of 0.05 on the **validation** set.

<<PASTE: the validation cost table (threshold, RF cost, LR cost) printed by the script>>

| Model | Cheapest validation threshold | Validation cost (INR) |
|---|---|---|
| Random forest | 0.30 | 53,100 |
| Logistic regression | 0.20 | 56,400 |

Only now, with both thresholds fixed, the test set was used once:

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Random forest (t = 0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression (t = 0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

Reference policies on the test set: no action INR 123,600 (1,200 × 103 churners); offer everybody INR 113,100 (300 × 377 stayers).

**Selected model: random forest**, chosen by validation cost (53,100 against 56,400), not by the test result. The validation cost curve is fairly flat, so the gap between the two models is small, and the logistic regression happened to do slightly better on the test set (51,000 against 54,900). Logistic regression is easier to explain to the retention desk, because each feature has a coefficient with a sign and a size, whereas the forest can only be summarised through feature importances. I still follow the validation result because the choice must not depend on the test set, and the forest has the lower expected cost on data it was not tuned on. On the test set it costs INR 54,900 (44% of the no-action cost, bar 74,160), recall 0.718 (bar 0.55) and F1 0.607 (bar 0.50).

### 7. Explain, persist and score

Top five random-forest features (importance):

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
| tenure_months | −0.51 | Newer subscribers churn more, so the first months are the risky period |
| n_failed_6m | +0.21 | Repeated failed payments raise churn risk, so fixing payment failures is a retention lever |

The selected pipeline is saved to `outputs/churn_model.joblib`; reloading it with `joblib.load` reproduces the original test predictions exactly. `outputs/test_scores.csv` has 480 rows with subscriber_id, churn_probability and churned.

**No test row leaked.** No imputer, scaler, encoder or threshold search saw test rows. Order of use:

| Order | Set | Used for |
|---|---|---|
| 1 | Train (1,440) | Fitting the preprocessing, the models and the grid searches |
| 2 | Validation (480) | Comparing models, the depth sweep and choosing the cost-based threshold |
| 3 | Test (480) | Used once, after the thresholds were fixed, for the final evaluation and `test_scores.csv` |

---

## Part C

### 1. K-means (standardised tenure_months, hours_watched_per_week, monthly_recharge_inr; 2,400 subscribers)

<<PASTE: the K, inertia and silhouette table for K = 2 to 8>>

Elbow reading: <<WRITE: where the inertia curve flattens, from your table>>. I chose **K = 4** (from {3, 4, 5}) because <<WRITE: your reason, for example that the segments are distinct and interpretable and the silhouette is similar to K = 3 and 5>>.

K = 8 always has lower inertia than K = 2 because every added centroid moves points closer to their centre, so inertia falls with each extra cluster (it would reach zero when K equals the number of subscribers). K = 2 has the best silhouette here because the data has one coarse split, and the silhouette rewards a few well-separated groups. Neither fact picks K alone, so the elbow, the silhouette and business interpretability have to be combined.

### 2. Segments (K = 4)

Cluster numbers are only labels with no order. The label `churned` is used only to describe segments, never to build them.

<<PASTE: segment profile table (size, mean tenure, mean weekly hours, mean monthly recharge, churn rate) and the segment names>>

| Segment | Business meaning | Recommended action |
|---|---|---|
| Premium (highest mean recharge) | <<WRITE>> | <<WRITE>> |
| At-Risk (highest churn rate) | <<WRITE>> | <<WRITE>> |
| Family Mainstream | <<WRITE>> | <<WRITE>> |
| Budget Regulars | <<WRITE>> | <<WRITE>> |

New subscriber by hand (tenure 4 months, 15 hours per week, monthly recharge INR 520): scaled with the fitted scaler, Euclidean distance to every centroid, nearest taken. <<PASTE: the distances and the nearest segment>>. `kmeans.predict` agrees. `outputs/segments.csv` has 2,400 rows (subscriber_id, segment_id, segment_name).

### 3. Collinearity, and a spend model with Ridge and Lasso

<<PASTE: correlation matrix of hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched>>

Pairs with absolute correlation above 0.9: hours–HD, hours–sports, hours–channels, HD–sports, HD–channels. <<PASTE: the five coefficients>>

Spend model (subscribers with churned = 0; 1,508 train rows and 378 test rows; StandardScaler then model; alpha chosen by 5-fold GridSearchCV on R²):

<<PASTE: table of best alpha, CV R², test R², MAE and RMSE for LinearRegression, Ridge and Lasso>>

Lasso coefficients that are exactly zero: tenure_months, hours_watched_per_week, channels_watched. Correlated features such as hours, channels and HD hours carry almost the same information, so keeping all of them adds little. Lasso's L1 penalty makes it cheaper to keep one of them and shrink the redundant ones to exactly zero.

**Stability experiment** (five random 80% subsamples of the training rows, `random_state` 0 to 4; population standard deviation, ddof = 0, of the coefficient of hours_watched_per_week on standardised data):

| Model | Std of the coefficient |
|---|---|
| LinearRegression | 1.95 |
| Ridge (alpha = 30) | 0.90 |

The Ridge coefficient moves much less between subsamples. When features are strongly correlated, an individual coefficient from plain linear regression should not be trusted or interpreted, because it can swing a lot with small changes in the data even though the predictions stay accurate.

### 4. Revenue at risk

For the 480 test subscribers, predicted next-cycle recharge from the Ridge pipeline (for every test subscriber, including those who left), and `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. Top 15 (`outputs/retention_priority.csv`):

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

### 1. Reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and `Content-Type` headers, sends the payload (model `openai/gpt-4o-mini`) to `mock_llm.post`, and returns the text only on status 200. It retries on 429 only, at most 3 retries, waiting 0.05 × 2ⁿ seconds before retry number n (n = 0, 1, 2). It raises a clear `LLMError` without retrying for 400, 401 and 404, and logs a warning when `finish_reason` is "length". Every function has a docstring.

**Live mode.** Setting the environment variable `LLM_MODE=live` makes the same function call `requests.post` against the real URL, with the key read from the environment variable `OPENROUTER_API_KEY`. In PowerShell: `$env:LLM_MODE = "live"` and `$env:OPENROUTER_API_KEY = "<your key>"`. The code contains no key; a key belongs only in the environment or in a `.env` file, which is listed in `.gitignore` and never committed. No live call is made when the project is run as described above.

Demonstrations (`client_demo.py`, `mock_llm.reset()` before each):

| Demonstration | Result |
|---|---|
| (a) No Authorization header / wrong URL | 401 / 404 |
| (b) `max_tokens=3` | `finish_reason` = "length" (text "I am") |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) Same question after "My name is Asha." and an assistant reply in the same list | "Your name is Asha." The model has no memory; the history must be sent every time |
| (d) 30 simple calls after a reset | 3 rate-limited responses recovered; 33 calls to `post` in total |

### 2. Prompt design and few-shot classification

Chain: `ChatPromptTemplate.from_messages(...) | llm_step | StrOutputParser()`, run on the 146 readable tickets (the four "..." tickets dropped), with `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak: `TICKET CLASSIFIER. Classify the ticket.` | 0 of 146 | 0 | 0.00% | 18 |
| Strong zero-shot (role, task, four labels, "only the label", no new labels) | 146 | 123 | 84.25% | 18 |
| Few-shot (strong prompt plus the 13 examples as `Ticket:` / `Label:` lines) | 146 | 142 | 97.26% | 18 |

Output: `outputs/ticket_classification.csv`.

The four tickets few-shot still gets wrong:

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the <<PASTE: plan name>> plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

What they have in common: each mentions two intents. Fix: add few-shot examples of mixed-intent tickets labelled by the first, main intent, and tell the model to choose the action the customer is asking for. If the desk needs both topics, change the output to a primary label plus an optional secondary one.

Chain-of-thought prompting is worth its extra tokens when the answer needs several reasoning steps or weighing conditions, such as calculations or applying a multi-rule policy, because the written steps raise accuracy there. It is not needed here because this is a single-step, four-label decision and few-shot examples already reach 97%, so the extra tokens would add cost without fixing the real problem, which is mixed-intent wording.

### 3. Validated structured extraction

`TicketRecord` (Pydantic): `subscriber_id` (optional string), `category` (billing, signal, plan_change, cancellation, other), `urgency` (integer, 1 to 5), `wants_refund` (boolean).

| Hand-made input | What Pydantic does |
|---|---|
| `urgency="3"` | Converted to the integer 3 |
| `urgency=9` | ValidationError: field `urgency`, error type `less_than_equal` |
| `category="refund"` | ValidationError: field `category`, error type `literal_error` |

The chain is `prompt | llm_step | PydanticOutputParser`, with the system message starting `TICKET EXTRACTOR` and embedding `parser.get_format_instructions()` through `partial`, and the human message exactly the ticket text. On a parse failure the run retries up to 2 times, appending the bad reply as an assistant message and a user message starting `VALIDATION ERROR:` with the error text. A ticket that still fails is recorded as `manual_review` and the run carries on. Output: `outputs/ticket_extractions.jsonl` (150 lines).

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

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks every 340 characters while `start + overlap < len(text)`. 13 chunks in total: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(b) Store.** In-memory `chromadb.Client()`, cosine distance set explicitly (`hnsw:space = cosine`), similarity reported as 1 − distance, `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")`, unique chunk ids and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.

**(c) Retrieval evaluation (16 questions)**

| Measure | Result |
|---|---|
| Correct file in the top 3 (12 answerable) | 12 of 12 |
| Top-1 file correct | 12 of 12 |
| Answerable top-1 similarity | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarity | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 of 12 |

Unanswerable questions: cricket final 0.069, paneer recipe −0.047, student discount 0.295, international roaming on the app 0.304.

Meaning-based search beats keyword matching here because embeddings place sentences with the same meaning close together even when the wording differs ("top-up money deducted" against "recharge amount debited"), while keyword counting only works if the question reuses the policy's exact words. The questions were deliberately paraphrased, so some of them share more words with the wrong file. The unanswerable question that comes closest to being mistaken for an answerable one is the international roaming question (0.304), because it is about a service the company might plausibly offer and shares ideas such as the app and availability with the policy text, while the cricket and recipe questions are obviously off-topic.

**(d) Calibration and grounding.** Rejection threshold 0.319 (midpoint between the lowest answerable similarity 0.334 and the highest unanswerable similarity 0.304). The margin is thin: the window between the two ranges is only 0.030 wide, so a different embedding build could move a borderline question, and I would report a flipped result rather than hide it. On this build nothing flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below the threshold; otherwise it sends a `POLICY ASSISTANT` system message (answer using only the context) and a `CONTEXT: ... QUESTION: ...` user message.

| Prompt | Result |
|---|---|
| Grounded | 12 of 12 answers contain the expected fact; 4 of 4 unanswerable questions get the fallback sentence |
| Ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold) | Every question gets the same confident invented answer ("...usually processed within 3 working days and the fee is typically INR 500") |

Output: `outputs/rag_eval.csv`.

**(e) Chunk size matters.**

| Setting | Chunks | Expected fact in the top-3 chunks | Grounded answers with the fact |
|---|---|---|---|
| size 400 / overlap 60 | 13 | 12 of 12 | 12 of 12 |
| size 200 / overlap 30 | 25 | 11 of 12 | 8 of 12 |

With 200-character chunks a rule and the words that support it are often cut into different pieces, so the retrieved text no longer holds the whole fact. Three small chunks also cover about half as much text as three large ones, so fewer relevant sentences reach the model.

### 5. Retention Copilot (`copilot.py`)

For each of the 15 subscribers in `outputs/retention_priority.csv`, `build_brief(subscriber_id)`:

1. reads tenure_months and the failed-recharge count from SQLite with SQL, and builds the full feature row with the same `features.py` function used in Part B (counts computed from recharges as of 2026-03-31, NULL sums as 0, missing values converted to NaN);
2. takes `churn_probability` from the file, re-scores the subscriber with `outputs/churn_model.joblib` and asserts the two agree to 4 decimals, then derives the risk band (High at 0.40 or above, Medium at 0.20 or above, otherwise Low);
3. reads the segment from `outputs/segments.csv`;
4. retrieves the top 3 policy chunks for the query "retention offer for a {band} risk subscriber with {tenure} months tenure and {n} failed recharges";
5. calls the model with a `RETENTION BRIEF` system message and a `FACTS: ... POLICY CONTEXT: ...` user message (tenure and failed recharges as integers);
6. validates the reply with the Pydantic model `RetentionBrief` (parse-and-retry as in task 3) plus consistency checks: same subscriber_id, same risk_band, and `policy_source` a real policy file.

Output: `outputs/retention_briefs.jsonl`.

Results: <<PASTE: "valid briefs: N of 15", the count per risk band, and the count per recommended action from the script output>>

Rule verified from the policy text (every brief follows it and carries `retention_offers_policy.txt` as its source):

| Condition | Offer |
|---|---|
| High with 3 or more failed recharges | Auto-renew setup call and 7 day grace extension |
| Otherwise High with tenure of 12 months or more | Loyalty discount of 15 percent on the next three recharges |
| Otherwise High | Free add-on pack for 2 months |
| Medium or Low | No retention offer applies |

<<PASTE: the per-subscriber rule table (subscriber, band, tenure, failed recharges, rule matches, source) printed by the script>>

TP01015 has a churn probability of about 0.40, right on the High cut-off; on this build it is High, so the counts above follow my own probabilities and the rule.

---

## Limitations and Next Steps

1. **Synthetic data.** Real subscriber behaviour is messier, and the strong signals in this data (support calls, tenure, payment failures) were built into the generator, so scores here are optimistic.
2. **A single time window.** Features cover October 2025 to March 2026 and churn is measured in April 2026 only, so there is no check on how the model holds up over time or across seasons.
3. **A deterministic mock instead of a real model.** Classification, extraction and brief results come from `mock_llm.py`, so they show the pipeline design and validation, not the accuracy, formatting slips, latency or cost of a real model.
4. **The priority list uses test-set subscribers.** Their outcomes are already known, so the list illustrates the method and is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The window between the lowest answerable and highest unanswerable similarity is only 0.030 wide, and the roaming question sits just under the threshold, so another embedding build could flip it. The retrieval evaluation set has only 16 questions.
6. **A close model choice.** The random forest and logistic regression differ little on validation cost and the cost curve is flat, so the choice between them is not strongly supported.

**Next steps:** run a live model through the `LLM_MODE=live` switch and compare it with the mock; validate on a later time window; build a larger retrieval evaluation set and calibrate the threshold with more unanswerable questions; check probability calibration; and monitor the manual-review rate and the share of High-risk subscribers in production.
