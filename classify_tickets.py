import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
import llm_client as c

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def llm_step(prompt_value):
    """Turn a LangChain prompt value into role/content dicts, call the API client and return the reply text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return c.call_llm(msgs)


def build_chain(system_text):
    """Return a chain: prompt template | plain function | StrOutputParser."""
    safe = system_text.replace("{", "{{").replace("}", "}}")          # braces would be read as variables
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | llm_step | StrOutputParser()


def run(system_text, texts):
    """Run every ticket text through the chain after resetting the mock; return replies and recovered 429 count."""
    mock_llm.reset()
    c.reset_stats()
    chain = build_chain(system_text)
    outs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outs, c.stats["rate_limited"]


# ---------------- data ----------------
tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets.text.str.strip() != "..."].reset_index(drop=True)   # drop the 4 unreadable tickets
assert len(tickets) == 146
texts = tickets.text.tolist()
shots = pd.read_csv("data/raw/few_shot_examples.csv")
assert len(shots) == 13

# ---------------- the three system prompts ----------------
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support triage assistant for a DTH television operator. "
          "Classify the customer's message into exactly one of these four labels: "
          "billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")
examples = "\n".join("Ticket: %s\nLabel: %s" % (r.text, r.label) for r in shots.itertuples())
FEW = STRONG + "\n\nExamples:\n" + examples

results = {}
for name, prompt in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
    outs, recovered = run(prompt, texts)
    valid = sum(o in LABELS for o in outs)
    correct = sum(o == t for o, t in zip(outs, tickets.true_category))
    results[name] = outs
    print("%-9s valid %3d of 146 | correct %3d (%.2f%%) | rate limits recovered %d" % (
        name, valid, correct, 100 * correct / 146, recovered))
    if name == "weak":
        assert valid == 0
    elif name == "zero_shot":
        assert valid == 146 and correct == 123 and recovered == 18
    else:
        assert valid == 146 and correct == 142 and recovered == 18

# ---------------- outputs ----------------
out = pd.DataFrame({"ticket_id": tickets.ticket_id, "true_category": tickets.true_category,
                    "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out.to_csv("outputs/ticket_classification.csv", index=False)

wrong = out[out.few_shot != out.true_category]
print("\nFew-shot mistakes (%d):" % len(wrong))
for r in wrong.itertuples():
    print("  %s true=%s predicted=%s | %s" % (r.ticket_id, r.true_category, r.few_shot,
          tickets.loc[tickets.ticket_id == r.ticket_id, "text"].iloc[0]))
print("\nAll D2 checks passed")