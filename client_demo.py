import mock_llm
import llm_client as c

msgs = [{"role": "user", "content": "Hello"}]
payload = {"model": c.MODEL, "messages": msgs, "temperature": 0.0, "max_tokens": 300}
ok_headers = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}

# (a) 401 and 404
mock_llm.reset()
r401 = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=payload)
mock_llm.reset()
r404 = mock_llm.post("https://example.com/wrong", headers=ok_headers, json=payload)
print("(a) no Authorization ->", r401.status_code, "| wrong URL ->", r404.status_code)
assert (r401.status_code, r404.status_code) == (401, 404)

# (b) finish_reason "length"
mock_llm.reset(); c.reset_stats()
out = c.call_llm_full(msgs, max_tokens=3)
print("(b) max_tokens=3 -> finish_reason:", out["finish_reason"], "| text:", out["text"])
assert out["finish_reason"] == "length"

# (c) the model has no memory
mock_llm.reset()
alone = c.call_llm([{"role": "user", "content": "What is my name?"}])
mock_llm.reset()
with_history = c.call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}])
print("(c) alone:", alone, "| with history:", with_history)
assert alone == "I do not know your name." and with_history == "Your name is Asha."

# (d) 30 calls trigger exactly 3 rate limits, all recovered
mock_llm.reset(); c.reset_stats()
for _ in range(30):
    c.call_llm(msgs)
print("(d) rate-limited responses recovered:", c.stats["rate_limited"],
      "| total calls to post:", mock_llm._state["calls"])
assert c.stats["rate_limited"] == 3 and mock_llm._state["calls"] == 33

print("\nAll D1 checks passed")