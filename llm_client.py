"""llm_client.py -- reliable client for a chat-completion API.
Uses the offline mock by default; set LLM_MODE=live to call a real endpoint with a key from the environment."""
import os
import time
import logging

import mock_llm

log = logging.getLogger("llm_client")

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05            # seconds; the wait before retry n is BASE_DELAY * 2**n
MAX_RETRIES = 3
URL = mock_llm.URL

stats = {"rate_limited": 0, "length": 0}      # counters read by the run scripts


class LLMError(RuntimeError):
    """Raised for an error that must not be retried (400, 401, 404) or when retries are used up."""


def reset_stats():
    """Zero the counters for rate-limited responses and truncated replies."""
    stats["rate_limited"] = 0
    stats["length"] = 0


def _is_live():
    """Return True when the environment variable LLM_MODE is set to 'live'."""
    return os.environ.get("LLM_MODE", "").lower() == "live"


def _build_headers():
    """Build the Authorization and Content-Type headers; in live mode the key comes from OPENROUTER_API_KEY."""
    if _is_live():
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("LLM_MODE=live needs the OPENROUTER_API_KEY environment variable")
    else:
        key = "mock-key"
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _post(headers, payload):
    """Send one request: mock_llm.post by default, requests.post when LLM_MODE=live."""
    if _is_live():
        import requests
        return requests.post(URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(URL, headers=headers, json=payload)


def _error_text(resp):
    """Extract a readable message from an error response."""
    try:
        return resp.json().get("error", {}).get("message", "")
    except Exception:
        return ""


def call_llm_full(messages, temperature=0.0, max_tokens=300):
    """Call the chat API with retries on 429 only; return {'text': ..., 'finish_reason': ...}.
    Raises LLMError at once for 400, 401, 404 (and any other non-200), and after 3 failed retries on 429."""
    headers = _build_headers()
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(MAX_RETRIES + 1):
        resp = _post(headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                stats["length"] += 1
                log.warning("reply was cut off (finish_reason=length); consider a larger max_tokens")
            return {"text": choice["message"]["content"], "finish_reason": finish}
        if code == 429:
            stats["rate_limited"] += 1
            if attempt == MAX_RETRIES:
                raise LLMError("still rate limited after %d retries" % MAX_RETRIES)
            time.sleep(BASE_DELAY * 2 ** attempt)        # retry number n waits BASE_DELAY * 2**n
            continue
        if code in (400, 401, 404):
            raise LLMError("HTTP %d (not retried): %s" % (code, _error_text(resp)))
        raise LLMError("Unexpected HTTP %d: %s" % (code, _error_text(resp)))


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat API and return only the reply text (see call_llm_full for the details)."""
    return call_llm_full(messages, temperature, max_tokens)["text"]