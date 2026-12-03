"""copilot.py -- Retention Copilot: re-scores a subscriber, retrieves policy, asks the model for a brief and validates it."""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client as c
import rag
from features import build_features, FEATURES, NUM_FEATURES, CAT_FEATURES

DB = "data/tataplay.db"
SNAPSHOT = "2026-03-31"
MODEL = joblib.load("outputs/churn_model.joblib")
PRIORITY = pd.read_csv("outputs/retention_priority.csv")
SEGMENTS = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
POLICY_FILES = set(os.listdir(rag.POLICY_DIR))
MAX_RETRIES = 2


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


class ConsistencyError(ValueError):
    """Raised when a schema-valid brief contradicts the facts that were sent."""


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write retention briefs for a DTH retention desk. "
          "Reply with one JSON object only. Use only the policy context.\n"
          + parser.get_format_instructions())


def risk_band(p):
    """High if the churn probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """Return the action the policy text prescribes for this band, tenure and failed-recharge count."""
    if band == "High" and n_failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if band == "High" and tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def feature_row(con, sid):
    """Build the one-row feature frame for re-scoring with the same function as Part B; None becomes NaN."""
    sub = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    row = build_features(sub, rech)[FEATURES].copy()
    for col in NUM_FEATURES:
        row[col] = pd.to_numeric(row[col], errors="coerce")
    for col in CAT_FEATURES:
        row[col] = row[col].astype(object).where(row[col].notna(), np.nan)
    return row


def check_consistency(brief, sid, band):
    """Raise ConsistencyError unless the brief repeats the id and band we sent and names a real policy file."""
    if brief.subscriber_id != sid:
        raise ConsistencyError("subscriber_id %s does not match %s" % (brief.subscriber_id, sid))
    if brief.risk_band != band:
        raise ConsistencyError("risk_band %s does not match %s" % (brief.risk_band, band))
    if brief.policy_source not in POLICY_FILES:
        raise ConsistencyError("policy_source %s is not a policy file" % brief.policy_source)


def build_brief(subscriber_id):
    """Produce and validate the retention brief for one subscriber; return a dict with facts, status and brief."""
    con = sqlite3.connect(DB)
    # (i) facts from SQLite, and the full feature row for re-scoring
    tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
                             (subscriber_id,)).fetchone()[0])
    n_failed = int(con.execute(
        "SELECT COALESCE(SUM(status = 'failed'), 0) FROM recharges WHERE subscriber_id = ? AND recharge_date <= ?",
        (subscriber_id, SNAPSHOT)).fetchone()[0])
    row = feature_row(con, subscriber_id)
    con.close()
    assert n_failed == int(row["n_failed_6m"].iloc[0])

    # (ii) probability from the file, re-scored with the saved model, band from the probability
    p_file = float(PRIORITY.loc[PRIORITY.subscriber_id == subscriber_id, "churn_probability"].iloc[0])
    p_new = float(MODEL.predict_proba(row)[:, 1][0])
    assert abs(p_file - p_new) < 0.00005, "re-scored probability differs: %.6f vs %.6f" % (p_file, p_new)
    band = risk_band(p_file)

    # (iii) segment, (iv) retrieval
    segment = SEGMENTS[subscriber_id]
    query = ("retention offer for a %s risk subscriber with %d months tenure and %d failed recharges"
             % (band, tenure, n_failed))
    hits = rag.retrieve(query, 3)
    context = "\n\n".join("[%s]\n%s" % (h["source"], h["text"]) for h in hits)

    # (v) model call
    user = ("FACTS:\nsubscriber_id: %s\nrisk_band: %s\ntenure_months: %d\nfailed_recharges_6m: %d\nsegment: %s\n\n"
            "POLICY CONTEXT:\n%s" % (subscriber_id, band, tenure, n_failed, segment, context))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    # (vi) validate with Pydantic and our own checks, retrying with the error text
    status, attempts, brief = "manual_review", 0, None
    for attempts in range(1, MAX_RETRIES + 2):
        text = c.call_llm(msgs)
        try:
            brief = parser.parse(text)
            check_consistency(brief, subscriber_id, band)
            status = "valid"
            break
        except (OutputParserException, ConsistencyError) as e:
            brief = None
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "VALIDATION ERROR: " + str(e)}]
    return {"subscriber_id": subscriber_id, "status": status, "attempts": attempts,
            "facts": {"churn_probability": round(p_file, 4), "risk_band": band, "tenure_months": tenure,
                      "failed_recharges_6m": n_failed, "segment": segment},
            "brief": brief.model_dump() if brief else None}


if __name__ == "__main__":
    mock_llm.reset(); c.reset_stats()
    results = [build_brief(s) for s in PRIORITY.subscriber_id]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    valid = [r for r in results if r["status"] == "valid"]
    print("valid briefs: %d of %d | rate limits recovered: %d" % (len(valid), len(results), c.stats["rate_limited"]))
    print("per risk band:", dict(Counter(r["facts"]["risk_band"] for r in results)))
    print("per action:")
    for a, n in Counter(r["brief"]["recommended_action"] for r in valid).items():
        print("  %d  %s" % (n, a))

    print("\nsubscriber  band    tenure failed  rule-expected == actual  source")
    ok_all = True
    for r in valid:
        fx, b = r["facts"], r["brief"]
        exp = expected_action(fx["risk_band"], fx["tenure_months"], fx["failed_recharges_6m"])
        ok = (b["recommended_action"] == exp) and b["policy_source"] == "retention_offers_policy.txt"
        ok_all &= ok
        print("%-10s  %-6s  %5d  %5d  %-22s  %s" % (r["subscriber_id"], fx["risk_band"], fx["tenure_months"],
              fx["failed_recharges_6m"], ok, b["policy_source"]))
    assert len(valid) == 15 and ok_all
    print("\nAll D5 checks passed")