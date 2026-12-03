import re
import numpy as np
import pandas as pd

import mock_llm
import llm_client as c
import rag

ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
ans = ev[ev.expected_file != ""].reset_index(drop=True)          # 12 answerable
una = ev[ev.expected_file == ""].reset_index(drop=True)          # 4 unanswerable
norm = lambda s: " ".join(s.split()).lower()

# ---------- (a) chunking ----------
policies = rag.load_policies()
counts = {n: len(rag.chunk_text(t)) for n, t in policies.items()}
print("chunks per file:", counts, "| total", sum(counts.values()))
assert sum(counts.values()) == 13

# ---------- (b)+(c) retrieval evaluation ----------
col = rag.build_collection(400, 60, "policies_400")
top = {q: rag.retrieve(q, 3, col) for q in ev.question}
top3 = sum(r.expected_file in [h["source"] for h in top[r.question]] for r in ans.itertuples())
top1 = sum(r.expected_file == top[r.question][0]["source"] for r in ans.itertuples())
sim_ans = [top[q][0]["similarity"] for q in ans.question]
sim_una = [top[q][0]["similarity"] for q in una.question]
print("\ntop-3 file hits: %d of 12 | top-1 file hits: %d of 12" % (top3, top1))
print("answerable top-1 similarity: %.3f to %.3f (mean %.3f)" % (min(sim_ans), max(sim_ans), np.mean(sim_ans)))
print("unanswerable top-1 similarities:", [round(s, 3) for s in sim_una])
for q, s in zip(una.question, sim_una):
    print("   %.3f  %s" % (s, q))
assert top3 == 12 and top1 == 12

# keyword baseline
def kw(text):
    """Lower-case words of a text minus the mock's stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP
file_words = {n: kw(t) for n, t in policies.items()}
def kw_pick(q):
    """Pick the policy file sharing the most words with the question (ties go to the alphabetically first file)."""
    return max(sorted(file_words), key=lambda n: len(file_words[n] & kw(q)))
base_hits = sum(kw_pick(r.question) == r.expected_file for r in ans.itertuples())
print("keyword baseline top-1 correct: %d of 12" % base_hits)
assert abs(base_hits - 9) <= 1

# ---------- (d) threshold, grounded vs ungrounded ----------
THRESH = (min(sim_ans) + max(sim_una)) / 2
print("\nthreshold %.3f | margin: lowest answerable %.3f, highest unanswerable %.3f (window %.3f)" % (
    THRESH, min(sim_ans), max(sim_una), min(sim_ans) - max(sim_una)))
assert min(sim_ans) > max(sim_una), "ranges overlap: report this honestly"

def run_all(collection, thr, grounded):
    """Answer all 16 questions after a fresh mock reset; return the list of answers."""
    mock_llm.reset(); c.reset_stats()
    return [rag.answer(q, thr, grounded, collection)["answer"] for q in ev.question]

grounded = run_all(col, THRESH, True)
ungrounded = run_all(col, None, False)

fact_ok = [norm(r.expected_fact) in norm(g) for r, g in zip(ev.itertuples(), grounded) if r.expected_file != ""]
fallback_ok = [g == rag.FALLBACK for r, g in zip(ev.itertuples(), grounded) if r.expected_file == ""]
print("grounded answers containing the expected fact: %d of 12" % sum(fact_ok))
print("unanswerable questions given the fallback: %d of 4" % sum(fallback_ok))
print("distinct ungrounded answers:", len(set(ungrounded)), "->", ungrounded[0])
assert sum(fact_ok) == 12 and sum(fallback_ok) == 4 and len(set(ungrounded)) == 1

out = pd.DataFrame({
    "question": ev.question, "expected_file": ev.expected_file,
    "top1_source": [top[q][0]["source"] for q in ev.question],
    "top1_similarity": [round(top[q][0]["similarity"], 4) for q in ev.question],
    "hit_at_3": [(r.expected_file in [h["source"] for h in top[r.question]]) if r.expected_file else "n/a"
                 for r in ev.itertuples()],
    "grounded_answer": [g.replace("\n", " ") for g in grounded],
    "ungrounded_answer": ungrounded})
out.to_csv("outputs/rag_eval.csv", index=False)

# ---------- (e) chunk size matters ----------
col2 = rag.build_collection(200, 30, "policies_200")
n2 = sum(len(rag.chunk_text(t, 200, 30)) for t in policies.values())
in_top3 = sum(norm(r.expected_fact) in norm(" ".join(h["text"] for h in rag.retrieve(r.question, 3, col2)))
              for r in ans.itertuples())
no_thr = run_all(col2, None, True)
with_thr = run_all(col2, THRESH, True)
ok = lambda outs: sum(norm(r.expected_fact) in norm(o) for r, o in zip(ev.itertuples(), outs) if r.expected_file != "")
print("\nsize 200 / overlap 30: %d chunks | fact in top-3 chunks: %d of 12 | grounded answers with fact: %d of 12"
      % (n2, in_top3, ok(no_thr)))
print("   (with the 0.32-style threshold applied: %d of 12)" % ok(with_thr))
assert n2 == 25
print("\nAll D4 checks passed")