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
) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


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
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": temperature,
    }
    return http_json("POST", f"{base_url.rstrip('/')}/v1/chat/completions", body)


def completion_logprobs(
    base_url: str,
    model: str,
    prompt: str,
    timeout: float = 600.0,
) -> dict[str, Any]:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 0,
        "echo": True,
        "logprobs": True,
        "top_logprobs": 1,
        "temperature": 0.0,
    }
    return http_json("POST", f"{base_url.rstrip('/')}/v1/completions", body, timeout=timeout)


def mean_logprob(response: dict[str, Any]) -> float | None:
    choices = response.get("choices") or []
    if not choices:
        return None
    logprobs = choices[0].get("logprobs") or {}
    token_lps = logprobs.get("token_logprobs") or []
    values = [float(v) for v in token_lps if v is not None]
    if not values:
        return None
    return sum(values) / len(values)
