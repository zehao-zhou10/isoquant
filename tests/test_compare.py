from __future__ import annotations

from isoquant.compare import _find_original, render_markdown


def test_find_original_prefers_reference():
    rows = [
        {"technique": "Qwen3.8-27B-my-method", "technique_params": {"role": "candidate"}},
        {"technique": "Qwen 3.8 27B", "technique_params": {"role": "reference"}},
    ]
    assert _find_original(rows)["technique"] == "Qwen 3.8 27B"


def test_render_markdown_mentions_original():
    rows = [
        {
            "technique": "Qwen 3.8 27B",
            "technique_params": {"role": "reference"},
            "metrics": {
                "perplexity": 5.2,
                "quality_score": 0.19,
                "accuracy_retention": 1.0,
                "state_dict_bytes": 17_700_000_000,
                "compression_ratio": 1.0,
            },
        },
        {
            "technique": "Qwen3.8-27B-my-method",
            "technique_params": {"role": "candidate"},
            "metrics": {
                "perplexity": 5.0,
                "quality_score": 0.2,
                "accuracy_retention": 1.04,
                "state_dict_bytes": 15_000_000_000,
                "compression_ratio": 1.18,
            },
        },
    ]
    md = render_markdown(
        rows,
        "demo",
        transform_source=r"C:\models\BF16\Qwen3.8-27B-BF16-00001-of-00002.gguf",
        reference_model="Qwen 3.8 27B",
    )
    assert "bf16" in md.lower()
    assert "Qwen 3.8 27B" in md
    assert "Reference" in md
