import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")

# ================= TASK 1: K-MEANS, K = 2..8 =================
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
Xs = scaler.fit_transform(subs[CLUSTER_COLS])          # the label 'churned' is NOT used here

print("K   inertia   silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    print("%d  %8.1f   %.3f" % (k, km.inertia_, silhouette_score(Xs, km.labels_)))

# ================= TASK 2: PROFILE, NAME, ASSIGN =================
K_FINAL = 4                                            # choose from {3, 4, 5} and justify in the README
kmeans = KMeans(n_clusters=K_FINAL, n_init=10, random_state=42).fit(Xs)
subs["segment_id"] = kmeans.labels_

profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")).round(2)
print("\nSegment profile (cluster numbers are only labels, with no order):")
print(profile)

# names: Premium = highest mean recharge, At-Risk = highest churn rate
premium_id = profile.mean_recharge.idxmax()
at_risk_id = profile.churn_rate.idxmax()
names = {premium_id: "Premium", at_risk_id: "At-Risk"}
rest = [s for s in profile.index if s not in names]
rest_sorted = profile.loc[rest].sort_values("mean_recharge")
for j, s in enumerate(rest_sorted.index):               # rename these after reading the profile
    names[s] = "Budget Regulars" if j == 0 else "Family Mainstream"
subs["segment_name"] = subs.segment_id.map(names)
print("\nNames:", names)

# by-hand assignment of a new subscriber: tenure 4, 15 hours/week, monthly recharge 520
new = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_COLS)
new_s = scaler.transform(new)                           # scale with the FITTED scaler
dist = np.sqrt(((kmeans.cluster_centers_ - new_s) ** 2).sum(axis=1))
nearest = int(np.argmin(dist))
print("\ndistance to each centroid:", dict(enumerate(dist.round(3))))
print("nearest centroid:", nearest, "(%s)" % names[nearest], "at distance %.3f" % dist[nearest])
assert nearest == int(kmeans.predict(new_s)[0])
print("kmeans.predict agrees")

subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
assert len(subs) == 2400

# ================= TASK 3(a): COLLINEARITY =================
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print("\nCorrelation matrix:"); print(corr.round(3))
print("Pairs with |correlation| > 0.9:")
for i in range(len(VIEW)):
    for j in range(i + 1, len(VIEW)):
        if abs(corr.iloc[i, j]) > 0.9:
            print("  %s - %s: %.3f" % (VIEW[i], VIEW[j], corr.iloc[i, j]))

# ================= TASK 3(b): SPEND MODEL =================
SPEND = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs.churned == 0]
Xr, yr = stay[SPEND], stay["next_cycle_recharge_inr"]
X_tr, X_te, y_tr, y_te = train_test_split(Xr, yr, test_size=0.2, random_state=42)
print("\nspend model rows: train %d, test %d" % (len(X_tr), len(X_te)))
assert (len(X_tr), len(X_te)) == (1508, 378)

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
def pipe(m): return Pipeline([("sc", StandardScaler()), ("m", m)])

fits = {"LinearRegression": pipe(LinearRegression()).fit(X_tr, y_tr)}
cv_r2 = {"LinearRegression": cross_val_score(pipe(LinearRegression()), X_tr, y_tr, cv=5, scoring="r2").mean()}
best_alpha = {}
for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    g = GridSearchCV(pipe(model), {"m__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)
    fits[name], cv_r2[name], best_alpha[name] = g.best_estimator_, g.best_score_, g.best_params_["m__alpha"]

print("\nmodel              alpha    CV R2   test R2    MAE    RMSE")
for name, p in fits.items():
    pred = p.predict(X_te)
    print("%-17s %6s   %.4f   %.4f   %6.2f  %6.2f" % (
        name, best_alpha.get(name, "-"), cv_r2[name], r2_score(y_te, pred),
        mean_absolute_error(y_te, pred), np.sqrt(mean_squared_error(y_te, pred))))

# ================= TASK 3(c): WHAT LASSO DROPPED =================
lasso_coef = pd.Series(fits["Lasso"].named_steps["m"].coef_, index=SPEND)
print("\nLasso coefficients:"); print(lasso_coef.round(3))
print("Exactly zero:", list(lasso_coef[lasso_coef == 0].index))

# ================= TASK 3(d): STABILITY EXPERIMENT =================
j = SPEND.index("hours_watched_per_week")
lin_c, rid_c = [], []
for k in range(5):
    sub_X = X_tr.sample(frac=0.8, random_state=k)
    sub_y = y_tr.loc[sub_X.index]
    lin_c.append(pipe(LinearRegression()).fit(sub_X, sub_y).named_steps["m"].coef_[j])
    rid_c.append(pipe(Ridge(alpha=30)).fit(sub_X, sub_y).named_steps["m"].coef_[j])
print("\nStd of the hours_watched_per_week coefficient over 5 subsamples (ddof=0):")
print("  LinearRegression %.2f | Ridge(alpha=30) %.2f" % (np.std(lin_c), np.std(rid_c)))
assert np.std(rid_c) < np.std(lin_c)

# ================= TASK 4: REVENUE AT RISK =================
scores = pd.read_csv("outputs/test_scores.csv")
test = scores.merge(subs, on="subscriber_id", suffixes=("", "_s"))
assert len(test) == 480
test["predicted_next_recharge_inr"] = fits["Ridge"].predict(test[SPEND])   # all 480, including leavers
test["revenue_at_risk_inr"] = test.churn_probability * test.predicted_next_recharge_inr

top = (test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
       [["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
         "revenue_at_risk_inr", "segment_name", "churned"]])
top.to_csv("outputs/retention_priority.csv", index=False)
print("\nTop 15 by revenue at risk:"); print(top.round(2).to_string(index=False))
print("Sum of revenue at risk: INR %.0f | actually churned: %d of 15" % (
    top.revenue_at_risk_inr.sum(), top.churned.sum()))
assert len(top) == 15 and top.churned.sum() >= 9
print("\nAll Part C checks passed")