import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")

NUM_FEATURES = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
                "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
                "channels_watched", "support_calls_90d",
                "n_success_6m", "n_failed_6m", "recency_days"]
CAT_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM_FEATURES + CAT_FEATURES
LEAK_COLS = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_features(subs: pd.DataFrame, rech: pd.DataFrame) -> pd.DataFrame:
    """Return subs with n_success_6m, n_failed_6m, recency_days computed as of 2026-03-31."""
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date"] <= SNAPSHOT]

    ok = rech[rech.status == "success"]
    bad = rech[rech.status == "failed"]

    out = subs.copy()
    out["n_success_6m"] = out.subscriber_id.map(ok.groupby("subscriber_id").size()).fillna(0).astype(int)
    out["n_failed_6m"] = out.subscriber_id.map(bad.groupby("subscriber_id").size()).fillna(0).astype(int)
    last_ok = ok.groupby("subscriber_id")["recharge_date"].max()
    last_dates = pd.Series(pd.to_datetime(last_ok.reindex(out.subscriber_id).values), index=out.index)
    out["recency_days"] = (SNAPSHOT - last_dates).dt.days   # NaN if there is no successful recharge
    return out