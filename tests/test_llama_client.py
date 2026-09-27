from __future__ import annotations

import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from isoquant.backend import llama_client


def _ok_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_http_json_retries_on_5xx_then_succeeds():
    first = urllib.error.HTTPError("http://x/v1", 503, "unavailable", {}, None)
    with patch.object(
        llama_client.urllib.request, "urlopen", side_effect=[first, _ok_response({"ok": True})]
    ) as mock:
        result = llama_client.http_json("GET", "http://x/v1", retries=2, backoff=0)
    assert result == {"ok": True}
    assert mock.call_count == 2


def test_http_json_does_not_retry_on_4xx():
    err = urllib.error.HTTPError("http://x/v1", 404, "not found", {}, None)
    with patch.object(llama_client.urllib.request, "urlopen", side_effect=err) as mock:
        with pytest.raises(urllib.error.HTTPError):
            llama_client.http_json("GET", "http://x/v1", retries=2, backoff=0)
    assert mock.call_count == 1


def test_http_json_retries_on_connection_error_then_succeeds():
    first = urllib.error.URLError("connection refused")
    with patch.object(
        llama_client.urllib.request, "urlopen", side_effect=[first, _ok_response({"ok": True})]
    ) as mock:
        result = llama_client.http_json("GET", "http://x/v1", retries=2, backoff=0)
    assert result == {"ok": True}
    assert mock.call_count == 2


def test_http_json_gives_up_after_retries():
    err = urllib.error.URLError("connection refused")
    with patch.object(llama_client.urllib.request, "urlopen", side_effect=err) as mock:
        with pytest.raises(urllib.error.URLError):
            llama_client.http_json("GET", "http://x/v1", retries=2, backoff=0)
    assert mock.call_count == 3  # initial + 2 retries
