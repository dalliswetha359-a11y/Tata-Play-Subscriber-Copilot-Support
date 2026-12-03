import pandas as pd, numpy as np, sqlite3, os

os.makedirs("data/clean", exist_ok=True)
subs_raw = pd.read_csv("data/raw/subscribers.csv")
rech_raw = pd.read_csv("data/raw/recharges.csv")

# ================= TASK 2: AUDIT =================
for name, df in [("subscribers", subs_raw), ("recharges", rech_raw)]:
    print(f"\n=== {name} ===")
    print("shape:", df.shape)
    print(df.dtypes)
    print(pd.DataFrame({"missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)}))

assert len(subs_raw) == 2415
assert subs_raw.duplicated().sum() == 15
assert subs_raw.subscriber_id.nunique() == 2400
assert subs_raw.age.isna().sum() == 99
assert ((subs_raw.age < 10) | (subs_raw.age > 100)).sum() == 6
assert subs_raw.payment_mode.isna().sum() == 116
assert subs_raw.city.nunique() == 22
assert subs_raw.auto_renew.nunique() == 6
assert subs_raw.next_cycle_recharge_inr.isna().sum() == 516
assert len(rech_raw) == 13055
assert rech_raw.duplicated().sum() == 60
assert rech_raw.recharge_id.nunique() == 12995
assert pd.to_numeric(rech_raw.amount_inr, errors="coerce").isna().sum() == 366
assert rech_raw.status.nunique() == 6
assert (~rech_raw.subscriber_id.isin(subs_raw.subscriber_id)).sum() == 10
print("\nAudit checks passed")

# ================= TASK 3: CLEAN SUBSCRIBERS =================
subs = subs_raw.drop_duplicates().copy()
assert len(subs) == 2400
print("\nduplicate subscriber rows removed:", len(subs_raw) - len(subs))

city_map = {"chennai": "Chennai", "madras": "Chennai", "mumbai": "Mumbai", "bombay": "Mumbai",
            "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "delhi": "Delhi", "new delhi": "Delhi",
            "hyderabad": "Hyderabad", "hyd": "Hyderabad", "pune": "Pune",
            "kolkata": "Kolkata", "calcutta": "Kolkata"}
city_before = subs.city.copy()
subs["city"] = subs.city.str.strip().str.lower().map(city_map)
print("city values changed:", (city_before != subs.city).sum())
assert subs.city.isna().sum() == 0 and subs.city.nunique() == 7

ar_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
ar_before = subs.auto_renew.copy()
subs["auto_renew"] = subs.auto_renew.str.strip().str.lower().map(ar_map)
print("auto_renew values changed:", (ar_before != subs.auto_renew).sum())
assert subs.auto_renew.isna().sum() == 0

bad_age = (subs.age < 10) | (subs.age > 100)
print("ages set to missing:", bad_age.sum())
subs.loc[bad_age, "age"] = np.nan          # no imputation in Part A

assert subs.city.value_counts().to_dict() == {"Mumbai": 524, "Delhi": 436, "Chennai": 391,
    "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156}
assert subs.auto_renew.value_counts().to_dict() == {"No": 1355, "Yes": 1045}
assert subs.age.isna().sum() == 104 and subs.payment_mode.isna().sum() == 114
assert subs.churned.sum() == 514
print("churn rate: %.2f%%" % (subs.churned.mean() * 100))
print("Subscriber cleaning checks passed")

# ================= TASK 4: CLEAN RECHARGES =================
r = rech_raw.drop_duplicates().copy()
print("\nduplicate recharge rows removed:", len(rech_raw) - len(r))
before = len(r)
r = r[r.subscriber_id.isin(subs.subscriber_id)].copy()
print("orphan recharge rows removed:", before - len(r))
assert len(r) == 12985

r["status"] = r.status.str.strip().str.lower()

amt = pd.to_numeric(r.amount_inr, errors="coerce")
bad = amt.isna()
price = subs.set_index("subscriber_id").monthly_recharge_inr
amt.loc[bad] = r.loc[bad, "subscriber_id"].map(price)
r["amount_inr"] = amt.astype(float)
print("amounts rebuilt:", bad.sum())
assert bad.sum() == 364

r["recharge_date"] = pd.to_datetime(r.recharge_date)

assert r.status.value_counts().to_dict() == {"success": 11442, "failed": 1422, "pending": 121}
assert round(r.loc[r.status == "success", "amount_inr"].sum()) == 6457573
print("Recharge cleaning checks passed")

plans = pd.read_csv("data/raw/plans.csv")
subs.to_csv("data/clean/subscribers.csv", index=False)
r.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)

# ================= TASK 5: SQLITE + QUERIES =================
if os.path.exists("data/tataplay.db"):
    os.remove("data/tataplay.db")
con = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", con, index=False)
r.assign(recharge_date=r.recharge_date.dt.strftime("%Y-%m-%d")).to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)

sql_text = open("sql/queries.sql").read()
queries = [q.strip() for q in sql_text.split(";") if "SELECT" in q]
q1, q2, q3, q4 = [pd.read_sql(q, con) for q in queries]

print("\n--- Q1 revenue by plan ---"); print(q1)
chk = (r[r.status == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
         .merge(plans, on="plan_id"))
print("pandas check (Premium):")
print(chk.groupby("plan_name").amount_inr.agg(["sum", "mean"]).loc[["Premium"]])
assert round(q1.set_index("plan_name").loc["Premium", "revenue"]) == 1471199

print("\n--- Q2 never successfully recharged ---")
print(len(q2), "subscribers;", int((q2.tenure_months == 0).sum()), "with tenure 0")
assert len(q2) == 76 and (q2.tenure_months == 0).sum() == 68

print("\n--- Q3 rank-1 counts per city ---")
print(q3[q3.rnk == 1].groupby("city").size())
print("ROW_NUMBER = 1 per city:", q3[q3.row_num == 1].groupby("city").size().to_dict())
print("\nKolkata first four rows:")
print(q3[q3.city == "Kolkata"].sort_values("row_num").head(4))

print("\n--- Q4 running total TP00010 ---")
print(q4)
assert len(q4) == 5 and round(q4.running_total.iloc[-1]) == 2490

con.close()
print("\nAll Part A checks passed")