from __future__ import annotations

from isoquant.backend.llama_client import mean_logprob


def test_mean_logprob():
    resp = {
        "choices": [
            {
                "logprobs": {
                    "token_logprobs": [-0.5, -1.0, None, -2.0],
                }
            }
        ]
    }
    assert mean_logprob(resp) == (-0.5 - 1.0 - 2.0) / 3
