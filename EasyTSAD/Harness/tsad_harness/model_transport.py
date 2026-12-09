"""Check that the configured worker model can complete a streaming request."""
from __future__ import annotations

import json
import time
from urllib.parse import urlsplit
from urllib.request import proxy_bypass_environment

import httpx

from .config import HarnessError


def probe(cfg) -> tuple[bool, str]:
    llm = cfg["llm"]
    responses = llm["wire_api"] == "responses"
    endpoint = "/responses" if responses else "/chat/completions"
    base = llm["base_url"].rstrip("/")
    url = urlsplit(base)
    env = cfg.network_env()
    proxy = None
    if not llm.get("bypass_proxy") and not proxy_bypass_environment(url.netloc, {"no": env.get("no_proxy", "")}):
        proxy = env.get(f"{url.scheme}_proxy") or env.get(f"{url.scheme.upper()}_PROXY")
    prompt = "Reply with OK."
    body = {"model": llm["model"], "stream": True}
    if responses:
        body.update(input=prompt, max_output_tokens=64)
    else:
        body.update(messages=[{"role": "user", "content": prompt}], max_tokens=64)
    deadline = time.monotonic() + 12
    try:
        headers = {"Authorization": "Bearer " + cfg.api_key(), "Accept": "text/event-stream"}
        with httpx.Client(proxy=proxy, trust_env=False, timeout=12) as client:
            with client.stream("POST", base + endpoint, headers=headers, json=body) as reply:
                if not reply.is_success:
                    return False, f"HTTP {reply.status_code}"
                for line in reply.iter_lines():
                    if time.monotonic() > deadline:
                        return False, "Model response timed out"
                    if not line.startswith("data:"):
                        continue
                    value = line[5:].strip()
                    if value == "[DONE]" and not responses:
                        return True, "Model stream completed"
                    try:
                        event = json.loads(value)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")
                    if event.get("error") or kind in ("error", "response.failed"):
                        return False, "Model returned a stream error"
                    if responses and kind == "response.completed":
                        return True, "Model stream completed"
                    if responses and kind == "response.incomplete":
                        response = event.get("response")
                        details = response.get("incomplete_details") if isinstance(response, dict) else None
                        if isinstance(details, dict) and details.get("reason") == "max_output_tokens":
                            return True, "Model reached the probe output limit"
                        return False, "Model did not complete the response"
    except (httpx.HTTPError, HarnessError, OSError, ValueError) as error:
        # Request or provider errors may contain headers or credentials.
        return False, type(error).__name__
    return False, "Model stream ended before completion"
