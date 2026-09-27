from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    timeout: float = 600.0,
    retries: int = 2,
    backoff: float = 1.0,
) -> dict[str, Any]:
    """JSON request with retries on transient failures.

    Retries connection errors, timeouts, and 5xx responses (idempotent for our
    GETs and for chat completions, which have no side effects). 4xx client errors
    (e.g. model-not-found) are raised immediately — retrying them is pointless.
    """
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(max(0, retries) + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if not (500 <= exc.code < 600) or attempt == retries:
                raise
        except OSError:
            # Connection refused/reset, socket errors, timeout (all OSError subclasses).
            if attempt == retries:
                raise
        time.sleep(backoff * (attempt + 1))
    raise RuntimeError("unreachable: http_json retry loop exited without a result")


def list_models(base_url: str) -> list[dict[str, Any]]:
    payload = http_json("GET", f"{base_url.rstrip('/')}/v1/models")
    return list(payload.get("data", []))


def find_model(base_url: str, model_id: str) -> dict[str, Any] | None:
    for row in list_models(base_url):
        if row.get("id") == model_id:
            return row
        if model_id in row.get("aliases", []):
            return row
    return None


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout: float = 600.0,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": temperature,
    }
    if chat_template_kwargs is not None:
        body["chat_template_kwargs"] = chat_template_kwargs
    return http_json("POST", f"{base_url.rstrip('/')}/v1/chat/completions", body, timeout=timeout)


def chat_text(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    timeout: float = 120.0,
    enable_thinking: bool = False,
) -> str:
    chat_template_kwargs = None if enable_thinking else {"enable_thinking": False}
    resp = chat_completion(
        base_url,
        model,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        chat_template_kwargs=chat_template_kwargs,
    )
    choices = resp.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if content:
        return str(content)
    return str(choice.get("text") or "")
