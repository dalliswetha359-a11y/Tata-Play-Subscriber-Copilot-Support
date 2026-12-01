import pandas as pd, numpy as np, sqlite3, os
os.makedirs("data/clean", exist_ok=True)
subs_raw = pd.read_csv("data/raw/subscribers.csv")
rech_raw = pd.read_csv("data/raw/recharges.csv")

for name, df in [("subscribers", subs_raw), ("recharges", rech_raw)]:
    print(name, df.shape)
    print(df.dtypes)
    print(pd.DataFrame({"missing": df.isna().sum(), "pct": (df.isna().mean()*100).round(2)}))

# Reference figures (assert each one)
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