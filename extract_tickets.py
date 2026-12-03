import json
from collections import Counter

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from typing import Literal, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
import llm_client as c

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---------- what Pydantic does with three hand-made inputs ----------
def show(label, **kw):
    """Try to build a TicketRecord and print the result or the field and error type reported."""
    try:
        print(label, "->", TicketRecord(**kw))
    except ValidationError as e:
        for err in e.errors():
            print(label, "-> field:", err["loc"][0], "| error type:", err["type"])

base = dict(subscriber_id=None, category="billing", wants_refund=False)
show('urgency="3" (string)', urgency="3", **base)
show("urgency=9", urgency=9, **base)
show('category="refund"', **{**base, "category": "refund"}, urgency=3)

# ---------- chain: prompt | function | parser ----------
parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. You extract structured data from customer support tickets. "
               "Reply with one JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),                                   # exactly the ticket text, nothing else
]).partial(format_instructions=parser.get_format_instructions())


def llm_step(prompt_value):
    """Convert the LangChain prompt value to role/content dicts, call the API client and return the reply text."""
    return c.call_llm([{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()])


text_chain = prompt | llm_step          # the parser is applied right after, so the raw reply stays available for retries
MAX_RETRIES = 2


def first_failure_kind(text):
    """Classify a first-attempt failure: unreadable ticket, chatty prose, urgency out of range or category outside the list."""
    try:
        data = json.loads(text)
    except Exception:
        return "not valid JSON: chatty prose" if "{" in text else "not valid JSON: unreadable ticket"
    if not isinstance(data.get("urgency"), int) or not 1 <= data["urgency"] <= 5:
        return "valid JSON, schema broken: urgency out of range"
    return "valid JSON, schema broken: category outside the list"


def extract(ticket_text, kinds):
    """Extract one ticket with up to 2 retries; return (status, attempts, record or None). Never raises."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt.invoke({"ticket": ticket_text}).to_messages()]
    for attempt in range(1, MAX_RETRIES + 2):
        text = c.call_llm(msgs)
        try:
            return "valid", attempt, parser.parse(text)
        except OutputParserException as e:
            if attempt == 1:
                kinds[first_failure_kind(text)] += 1
            if attempt == MAX_RETRIES + 1:
                break
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "VALIDATION ERROR: " + str(e)}]
    return "manual_review", MAX_RETRIES + 1, None


# ---------- run all 150 tickets in file order ----------
tickets = pd.read_csv("data/raw/tickets.csv")
assert len(tickets) == 150
mock_llm.reset(); c.reset_stats()
kinds, rows, records = Counter(), [], []
for r in tickets.itertuples():
    status, attempts, rec = extract(r.text, kinds)
    rows.append({"ticket_id": r.ticket_id, "status": status, "attempts": attempts,
                 "record": json.loads(rec.model_dump_json()) if rec else None})
    if rec:
        records.append(rec)

with open("outputs/ticket_extractions.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

first = sum(r["status"] == "valid" and r["attempts"] == 1 for r in rows)
after1 = sum(r["status"] == "valid" and r["attempts"] == 2 for r in rows)
manual = sum(r["status"] == "manual_review" for r in rows)
print("\nvalid on first attempt:", first, "| valid after one retry:", after1, "| manual_review:", manual)
print("first-attempt failures:", sum(kinds.values()))
for k, v in kinds.items():
    print("  %-52s %d" % (k, v))
print("rate-limited responses recovered:", c.stats["rate_limited"])
print("valid records:", len(records), "| wants_refund true:", sum(x.wants_refund for x in records),
      "| null subscriber_id:", sum(x.subscriber_id is None for x in records))

assert (first, after1, manual) == (118, 28, 4)
assert sum(kinds.values()) == 32 and c.stats["rate_limited"] == 23
assert len(records) == 146 and sum(x.wants_refund for x in records) == 31
assert sum(x.subscriber_id is None for x in records) == 75
print("\nAll D3 checks passed")