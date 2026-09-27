from __future__ import annotations

from collections import Counter
from unittest.mock import patch

import pytest

import isoquant.mcqa as mcqa
from isoquant.mcqa import QUESTIONS, build_prompt, evaluate_mcqa, extract_choice


def test_question_set_is_balanced():
    counts = Counter(q["answer"] for q in QUESTIONS)
    assert len(QUESTIONS) == 44
    assert counts["A"] == 11
    assert counts["B"] == 11
    assert counts["C"] == 11
    assert counts["D"] == 11
    for q in QUESTIONS:
        assert len(q["options"]) == 4
        assert q["answer"] in "ABCD"
        # the gold option text must actually appear at the gold letter's position
        gold_letter_idx = "ABCD".index(q["answer"])
        assert q["options"][gold_letter_idx]  # non-empty


def test_build_prompt_contains_parts():
    prompt = build_prompt(QUESTIONS[0])
    assert "7 × 8" in prompt
    assert "A. 56" in prompt
    assert "B. 49" in prompt
    assert "Answer with only the single letter" in prompt


def test_extract_choice_letter_formats():
    options = ["56", "49", "54", "63"]
    assert extract_choice("A", options) == "A"
    assert extract_choice("  a ", options) == "A"
    assert extract_choice("A)", options) == "A"
    assert extract_choice("A. 56", options) == "A"
    assert extract_choice("The answer is C", options) == "C"
    assert extract_choice("answer: B", options) == "B"
    assert extract_choice("I think it is D.", options) == "D"


def test_extract_choice_option_text_fallback():
    options = ["56", "49", "54", "63"]
    assert extract_choice("56", options) == "A"
    assert extract_choice("49", options) == "B"


def test_extract_choice_no_signal_is_none():
    assert extract_choice("blah blah", ["56", "49", "54", "63"]) is None
    assert extract_choice("", ["56", "49", "54", "63"]) is None
    assert extract_choice(None, ["56", "49", "54", "63"]) is None


def test_evaluate_mcqa_all_correct():
    qs = QUESTIONS[:4]  # gold answers: A, B, C, D
    with patch.object(mcqa, "chat_text", side_effect=["A", "B", "C", "D"]):
        result = evaluate_mcqa("http://x", "model", questions=qs, max_tokens=8)
    assert result["n"] == 4
    assert result["correct"] == 4
    assert result["accuracy"] == 1.0
    assert result["per_domain"]["math"] == 1.0
    assert all(s["correct"] for s in result["samples"])


def test_evaluate_mcqa_fixed_guess_scores_chance_level():
    # Model always answers "A". Gold set for QUESTIONS[:4] is A, B, C, D,
    # so it should be correct exactly once.
    qs = QUESTIONS[:4]
    with patch.object(mcqa, "chat_text", return_value="A"):
        result = evaluate_mcqa("http://x", "model", questions=qs)
    assert result["correct"] == 1
    assert result["accuracy"] == 0.25


def test_letter_stats_computes_cc_and_kappa():
    # all correct -> cc = 1.0, kappa = 1.0
    perfect = [
        {"chosen": "A", "gold": "A", "correct": True},
        {"chosen": "B", "gold": "B", "correct": True},
        {"chosen": "C", "gold": "C", "correct": True},
        {"chosen": "D", "gold": "D", "correct": True},
    ]
    s = mcqa._letter_stats(perfect, 1.0)
    assert s["accuracy_cc"] == pytest.approx(1.0)
    assert s["kappa"] == pytest.approx(1.0)

    # always-guess-A on gold A,B,C,D -> accuracy 0.25 -> cc 0.0, kappa 0.0 (chance -> zero)
    guesser = [
        {"chosen": "A", "gold": "A", "correct": True},
        {"chosen": "A", "gold": "B", "correct": False},
        {"chosen": "A", "gold": "C", "correct": False},
        {"chosen": "A", "gold": "D", "correct": False},
    ]
    s2 = mcqa._letter_stats(guesser, 0.25)
    assert s2["accuracy_cc"] == pytest.approx(0.0)
    assert s2["kappa"] == pytest.approx(0.0)
    assert s2["letter_pred"]["A"] == pytest.approx(1.0)
    assert s2["letter_gold"]["D"] == pytest.approx(0.25)


def test_evaluate_returns_chance_correction_and_kappa():
    qs = QUESTIONS[:4]  # gold A, B, C, D
    with patch.object(mcqa, "chat_text", side_effect=["A", "B", "C", "D"]):
        perfect = evaluate_mcqa("http://x", "model", questions=qs)
    assert perfect["accuracy"] == 1.0
    assert perfect["accuracy_cc"] == pytest.approx(1.0)
    assert perfect["kappa"] == pytest.approx(1.0)

    with patch.object(mcqa, "chat_text", return_value="A"):
        guesser = evaluate_mcqa("http://x", "model", questions=qs)
    assert guesser["accuracy"] == pytest.approx(0.25)
    assert guesser["accuracy_cc"] == pytest.approx(0.0)
    assert guesser["kappa"] == pytest.approx(0.0)
    assert guesser["letter_pred"]["A"] == pytest.approx(1.0)


def test_load_benchmark_returns_standard_set():
    from isoquant.mcqa import _BENCHMARK_PATH, load_benchmark

    assert _BENCHMARK_PATH.is_file(), "bundled MC benchmark is a required asset"
    qs = load_benchmark()
    assert len(qs) >= 400  # the standard MMLU sample, not the 44-question fallback
    assert len({q["domain"] for q in qs}) >= 40  # stratified across many MMLU subjects
    for q in qs:
        assert len(q["options"]) == 4
        assert q["answer"] in "ABCD"
        assert q["q"].strip()


def test_evaluate_mcqa_handles_per_question_errors():
    qs = QUESTIONS[:2]
    with patch.object(mcqa, "chat_text", side_effect=RuntimeError("boom")):
        result = evaluate_mcqa("http://x", "model", questions=qs)
    assert result["n"] == 2
    assert result["correct"] == 0
    assert result["accuracy"] == 0.0
    assert "error" in result["samples"][0]
    assert "error" in result["samples"][1]
