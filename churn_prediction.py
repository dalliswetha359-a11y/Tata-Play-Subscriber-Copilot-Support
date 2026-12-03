import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from features import build_features, NUM_FEATURES, CAT_FEATURES, FEATURES, LEAK_COLS

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")

df = build_features(subs, rech)
assert df.recency_days.isna().sum() == 76
y = df.churned
print("class balance:", y.sum(), "of", len(y), "= %.2f%%" % (y.mean() * 100))   # 514 of 2400, 21.42%

# ---- three-way split
X = df[FEATURES + LEAK_COLS]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
assert (len(X_train), len(X_val), len(X_test)) == (1440, 480, 480)
assert (y_train.sum(), y_val.sum(), y_test.sum()) == (308, 103, 103)

def make_pre(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])

# ---- leakage experiment
def rf_scores(num, cat):
    p = Pipeline([("pre", make_pre(num, cat)),
                  ("m", RandomForestClassifier(n_estimators=100, random_state=42))])
    p.fit(X_train[num + cat], y_train)
    pred = p.predict(X_val[num + cat])
    return accuracy_score(y_val, pred), f1_score(y_val, pred)

leak = rf_scores(NUM_FEATURES + ["next_cycle_recharge_inr"], CAT_FEATURES + ["closure_request_logged"])
clean = rf_scores(NUM_FEATURES, CAT_FEATURES)
print("with leakage   acc %.3f F1 %.3f" % leak)     # about 0.983 / 0.961
print("without leakage acc %.3f F1 %.3f" % clean)   # about 0.82 / 0.51
assert leak[0] > 0.95 and abs(clean[0] - 0.82) < 0.03 and abs(clean[1] - 0.51) < 0.03

# ================= TASK 3: PREPROCESSING =================
pre = make_pre(NUM_FEATURES, CAT_FEATURES)
pre.fit(X_train[FEATURES])                       # TRAIN rows only
Xt = pre.transform(X_train[FEATURES])
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt

num_pipe = pre.named_transformers_["num"]
learned_median_age = num_pipe.named_steps["imp"].statistics_[NUM_FEATURES.index("age")]
scaler_mean_tenure = num_pipe.named_steps["sc"].mean_[NUM_FEATURES.index("tenure_months")]
print("output columns:", Xt.shape[1])                              # 31
print("learned median age:", learned_median_age)                   # 38.0
print("scaler mean tenure (train): %.2f | full-data mean: %.2f"
      % (scaler_mean_tenure, df.tenure_months.mean()))             # 22.65 vs 22.46
print("any NaN after transform:", bool(np.isnan(Xt).any()))        # False
assert Xt.shape[1] == 31 and learned_median_age == 38.0
assert not np.isnan(Xt).any()
assert abs(scaler_mean_tenure - 22.65) < 0.01

# ================= TASK 4: BASELINE, SIMPLE MODELS, OVERFITTING =================
def make_pipe(model):
    return Pipeline([("pre", make_pre(NUM_FEATURES, CAT_FEATURES)), ("m", model)])

Xtr, Xva = X_train[FEATURES], X_val[FEATURES]

# majority-class baseline (always "stays")
base = np.zeros(len(y_val), dtype=int)
print("\nbaseline  acc %.3f  F1 %.3f" % (accuracy_score(y_val, base), f1_score(y_val, base, zero_division=0)))

# logistic regression
lr = make_pipe(LogisticRegression(max_iter=1000)).fit(Xtr, y_train)
p = lr.predict(Xva)
print("logreg    acc %.3f  prec %.3f  rec %.3f  F1 %.3f" % (
    accuracy_score(y_val, p), precision_score(y_val, p), recall_score(y_val, p), f1_score(y_val, p)))

# unrestricted tree and default forest: train accuracy vs validation F1
for name, m in [("tree", DecisionTreeClassifier(random_state=42)),
                ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
    pipe = make_pipe(m).fit(Xtr, y_train)
    print("%-7s train acc %.3f | val F1 %.3f" % (
        name, accuracy_score(y_train, pipe.predict(Xtr)), f1_score(y_val, pipe.predict(Xva))))

# depth sweep
print("\ndepth  train_acc  val_F1")
for d in range(1, 11):
    pipe = make_pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(Xtr, y_train)
    print("%5d  %.3f      %.3f" % (d, accuracy_score(y_train, pipe.predict(Xtr)),
                                    f1_score(y_val, pipe.predict(Xva))))
    

# ================= TASK 5: TUNING WITH CROSS-VALIDATION =================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid = GridSearchCV(
    make_pipe(LogisticRegression(max_iter=1000)),
    {"m__C": [0.01, 0.1, 1, 10, 100]},
    cv=cv, scoring="f1")
rf_grid = GridSearchCV(
    make_pipe(RandomForestClassifier(random_state=42)),
    {"m__n_estimators": [50, 100, 150],
     "m__max_depth": [3, 4, 5, 6, 8],
     "m__max_features": [3, 4, 5]},
    cv=cv, scoring="f1", n_jobs=-1)

lr_grid.fit(Xtr, y_train)        # TRAIN rows only
rf_grid.fit(Xtr, y_train)

def summarize(name, g):
    res = g.cv_results_
    i = g.best_index_
    n_comb = len(res["params"])
    print("\n%s: %d combinations, %d fits" % (name, n_comb, n_comb * cv.get_n_splits()))
    print("  best params:", g.best_params_)
    print("  best CV F1 mean %.3f  std %.3f" % (res["mean_test_score"][i], res["std_test_score"][i]))

summarize("Logistic regression", lr_grid)
summarize("Random forest", rf_grid)
assert len(rf_grid.cv_results_["params"]) == 45

print("\nLR mean CV F1 by C:")
for p, m in zip(lr_grid.cv_results_["params"], lr_grid.cv_results_["mean_test_score"]):
    print("  C=%-6s %.3f" % (p["m__C"], m))

best_lr, best_rf = lr_grid.best_estimator_, rf_grid.best_estimator_

# ================= TASK 6: COST-BASED THRESHOLD, THEN TEST =================
COST_FN, COST_FP = 1200, 300
thresholds = np.round(np.arange(0.10, 0.90 + 1e-9, 0.05), 2)

def counts_at(y_true, proba, t):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return tn, fp, fn, tp

def cost_of(fp, fn):
    return COST_FN * fn + COST_FP * fp

models = {"Random forest": best_rf, "Logistic regression": best_lr}

# --- 1) validation cost curves -> cheapest threshold per model (test set not used)
val_proba = {n: m.predict_proba(Xva)[:, 1] for n, m in models.items()}
chosen_t, val_cost = {}, {}
print("\nValidation cost by threshold")
print("thresh   RF_cost   LR_cost")
for t in thresholds:
    rf_c = cost_of(*counts_at(y_val, val_proba["Random forest"], t)[1:3])
    lr_c = cost_of(*counts_at(y_val, val_proba["Logistic regression"], t)[1:3])
    print("%.2f   %8d  %8d" % (t, rf_c, lr_c))
for n in models:
    costs = [cost_of(*counts_at(y_val, val_proba[n], t)[1:3]) for t in thresholds]
    i = int(np.argmin(costs))
    chosen_t[n], val_cost[n] = float(thresholds[i]), costs[i]
    print("%s: cheapest threshold %.2f, validation cost INR %d" % (n, chosen_t[n], val_cost[n]))

# --- 2) choose the model by VALIDATION cost (never by the test result)
selected = min(val_cost, key=val_cost.get)
print("Selected by validation cost:", selected)

# --- 3) only now: evaluate both on the test set at their chosen thresholds
Xte = X_test[FEATURES]
test_report = {}
print("\nTest-set results (thresholds fixed from validation)")
for n, m in models.items():
    proba = m.predict_proba(Xte)[:, 1]
    pred = (proba >= chosen_t[n]).astype(int)
    tn, fp, fn, tp = counts_at(y_test, proba, chosen_t[n])
    cost = cost_of(fp, fn)
    test_report[n] = dict(proba=proba, pred=pred, cost=cost, tn=tn, fp=fp, fn=fn, tp=tp,
                          prec=precision_score(y_test, pred), rec=recall_score(y_test, pred),
                          f1=f1_score(y_test, pred))
    print("%-20s t=%.2f  TN %d FP %d FN %d TP %d | prec %.3f rec %.3f F1 %.3f | cost INR %d" % (
        n, chosen_t[n], tn, fp, fn, tp, test_report[n]["prec"], test_report[n]["rec"],
        test_report[n]["f1"], cost))

no_action = COST_FN * int(y_test.sum())                       # 123,600
offer_all = COST_FP * int((y_test == 0).sum())                # 113,100
print("No action: INR %d | Offer everybody: INR %d" % (no_action, offer_all))

sel = test_report[selected]
print("\nSelected model bars:  cost %d <= %d: %s | recall %.3f >= 0.55: %s | F1 %.3f >= 0.50: %s" % (
    sel["cost"], 0.6 * no_action, sel["cost"] <= 0.6 * no_action,
    sel["rec"], sel["rec"] >= 0.55, sel["f1"], sel["f1"] >= 0.50))
assert no_action == 123600 and offer_all == 113100
assert sel["cost"] <= 0.6 * no_action and sel["rec"] >= 0.55 and sel["f1"] >= 0.50

sel_model, sel_t = models[selected], chosen_t[selected]

# ================= TASK 7: EXPLAIN, PERSIST, SCORE =================
# (a) random-forest importances (top 5) and logistic-regression coefficient signs
rf_names = best_rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(best_rf.named_steps["m"].feature_importances_, index=rf_names).sort_values(ascending=False)
print("\nTop 5 random-forest features:")
print(imp.head(5).round(3))

lr_names = best_lr.named_steps["pre"].get_feature_names_out()
coef = pd.Series(best_lr.named_steps["m"].coef_[0], index=lr_names)
print("\nLogistic regression coefficients (standardised features):")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
    print("  %-26s %+.2f" % (f, coef[f]))

# (b) save the selected pipeline, reload it, and prove identical test predictions
joblib.dump(sel_model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
orig_proba = sel_model.predict_proba(Xte)[:, 1]
new_proba = reloaded.predict_proba(Xte)[:, 1]
assert np.array_equal(orig_proba, new_proba)
assert np.array_equal((orig_proba >= sel_t).astype(int), (new_proba >= sel_t).astype(int))
print("\nReloaded model reproduces the original test predictions exactly")

# (c) test scores for the 480 test subscribers
scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": orig_proba,
    "churned": y_test.values,
})
assert len(scores) == 480
scores.to_csv("outputs/test_scores.csv", index=False)
print("Wrote outputs/test_scores.csv:", scores.shape, "| selected:", selected, "| threshold:", sel_t)
print("\nAll Part B checks passed")