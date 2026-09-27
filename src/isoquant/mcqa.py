from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from isoquant.backend.llama_client import chat_text

# Fixed multiple-choice set used as the quality signal for served models.
# Answer letters are balanced (11 A / 11 B / 11 C / 11 D) so a model that
# always guesses one letter cannot score above chance (~25%).
QUESTIONS: list[dict[str, Any]] = [
    {"q": "What is 7 × 8?", "options": ["56", "49", "54", "63"], "answer": "A", "domain": "math"},
    {"q": "What is the square root of 81?", "options": ["7", "9", "8", "11"], "answer": "B", "domain": "math"},
    {"q": "What is 15% of 200?", "options": ["25", "40", "30", "35"], "answer": "C", "domain": "math"},
    {"q": "What is the next prime number after 7?", "options": ["9", "10", "13", "11"], "answer": "D", "domain": "math"},
    {"q": "What is 1/2 + 1/4?", "options": ["3/4", "1", "1/2", "2/3"], "answer": "A", "domain": "math"},
    {"q": "What is 12 ÷ 4 × 2?", "options": ["3", "6", "1.5", "24"], "answer": "B", "domain": "math"},
    {"q": "What is the area of a rectangle with length 3 and width 4?", "options": ["7", "24", "12", "14"], "answer": "C", "domain": "math"},
    {"q": "What is 3² + 4²?", "options": ["7", "12", "5", "25"], "answer": "D", "domain": "math"},
    {"q": "What is the chemical symbol for gold?", "options": ["Au", "Ag", "Gd", "Go"], "answer": "A", "domain": "science"},
    {"q": "Which planet is closest to the Sun?", "options": ["Venus", "Mercury", "Mars", "Earth"], "answer": "B", "domain": "science"},
    {"q": "What is H2O commonly known as?", "options": ["Hydrogen", "Oxygen", "Water", "Salt"], "answer": "C", "domain": "science"},
    {"q": "Which force pulls objects toward the Earth?", "options": ["Magnetism", "Friction", "Tension", "Gravity"], "answer": "D", "domain": "science"},
    {"q": "How many bones are in the adult human body?", "options": ["206", "186", "226", "256"], "answer": "A", "domain": "science"},
    {"q": "Which gas do plants primarily absorb for photosynthesis?", "options": ["Oxygen", "Carbon dioxide", "Nitrogen", "Helium"], "answer": "B", "domain": "science"},
    {"q": "Approximate speed of light in a vacuum?", "options": ["3×10^6 m/s", "3×10^10 m/s", "3×10^8 m/s", "3×10^5 m/s"], "answer": "C", "domain": "science"},
    {"q": "Which is the smallest planet in our solar system?", "options": ["Venus", "Mars", "Jupiter", "Mercury"], "answer": "D", "domain": "science"},
    {"q": "What do you use to write on a whiteboard?", "options": ["Marker", "Pencil", "Crayon", "Chalk"], "answer": "A", "domain": "common_sense"},
    {"q": "Which is generally the heaviest?", "options": ["A feather", "A rock", "A leaf", "A sheet of paper"], "answer": "B", "domain": "common_sense"},
    {"q": "How many days are in a leap year?", "options": ["364", "365", "366", "367"], "answer": "C", "domain": "common_sense"},
    {"q": "What do honeybees produce?", "options": ["Milk", "Jam", "Sugar", "Honey"], "answer": "D", "domain": "common_sense"},
    {"q": "Which animal lays eggs?", "options": ["Chicken", "Dog", "Cat", "Cow"], "answer": "A", "domain": "common_sense"},
    {"q": "How many wheels does a standard bicycle have?", "options": ["1", "2", "3", "4"], "answer": "B", "domain": "common_sense"},
    {"q": "Which of the following is a fruit?", "options": ["Carrot", "Broccoli", "Tomato", "Potato"], "answer": "C", "domain": "common_sense"},
    {"q": "How many months have 28 days?", "options": ["1", "2", "6", "12"], "answer": "D", "domain": "common_sense"},
    {"q": "What is the past tense of 'go'?", "options": ["Went", "Goes", "Going", "Gone"], "answer": "A", "domain": "language"},
    {"q": "Which word is a synonym of 'happy'?", "options": ["Sad", "Glad", "Angry", "Tired"], "answer": "B", "domain": "language"},
    {"q": "What is the plural of 'child'?", "options": ["Childs", "Childes", "Children", "Kids"], "answer": "C", "domain": "language"},
    {"q": "Which word is an antonym of 'hot'?", "options": ["Warm", "Cool", "Mild", "Cold"], "answer": "D", "domain": "language"},
    {"q": "Which of the following is a noun?", "options": ["Happiness", "Run", "Jump", "Fast"], "answer": "A", "domain": "language"},
    {"q": "Fill in the blank: 'She ___ to school every day.'", "options": ["go", "goes", "going", "went"], "answer": "B", "domain": "language"},
    {"q": "Which word is a verb?", "options": ["Big", "Blue", "Sing", "Tall"], "answer": "C", "domain": "language"},
    {"q": "Which word is a synonym of 'quick'?", "options": ["Slow", "Late", "Calm", "Fast"], "answer": "D", "domain": "language"},
    {"q": "What is the capital of France?", "options": ["Paris", "London", "Berlin", "Madrid"], "answer": "A", "domain": "geography"},
    {"q": "Which is the largest ocean on Earth?", "options": ["Atlantic", "Pacific", "Indian", "Arctic"], "answer": "B", "domain": "geography"},
    {"q": "What is the capital of Japan?", "options": ["Seoul", "Beijing", "Tokyo", "Osaka"], "answer": "C", "domain": "geography"},
    {"q": "What is the tallest mountain in the world?", "options": ["K2", "Kanchenjunga", "Mount McKinley", "Mount Everest"], "answer": "D", "domain": "geography"},
    {"q": "Which is the largest country by area?", "options": ["Russia", "China", "Canada", "United States"], "answer": "A", "domain": "geography"},
    {"q": "What is the capital of Australia?", "options": ["Sydney", "Canberra", "Melbourne", "Brisbane"], "answer": "B", "domain": "geography"},
    {"q": "What does HTML stand for?", "options": ["High Text Markup", "Home Tool Markup", "HyperText Markup Language", "Hyperlink Text Mode"], "answer": "C", "domain": "cs"},
    {"q": "Which of the following is a programming language?", "options": ["HTTP", "HTML", "JSON", "Python"], "answer": "D", "domain": "cs"},
    {"q": "What is the binary representation of decimal 5?", "options": ["101", "110", "100", "111"], "answer": "A", "domain": "cs"},
    {"q": "What does CPU stand for?", "options": ["Computer Personal Unit", "Central Processing Unit", "Central Program Utility", "Core Processing Unit"], "answer": "B", "domain": "cs"},
    {"q": "Which data structure uses FIFO ordering?", "options": ["Stack", "Tree", "Queue", "Graph"], "answer": "C", "domain": "cs"},
    {"q": "How many bits are in a byte?", "options": ["4", "16", "32", "8"], "answer": "D", "domain": "cs"},
]

_LETTERS = "ABCD"

# Fixed standard MC benchmark (a seeded, stratified MMLU sample) bundled with the
# package. Replaces the small built-in set for reliable, comparable quality signal.
_BENCHMARK_PATH = Path(__file__).parent / "assets" / "mc_benchmark.json"


def load_benchmark() -> list[dict[str, Any]]:
    """Load the fixed standard MC benchmark; fall back to the built-in set if absent.

    Normalizes any schema to the ``{q, options, answer, domain}`` shape used by
    ``build_prompt`` / ``extract_choice`` / ``evaluate_mcqa``.
    """
    if not _BENCHMARK_PATH.is_file():
        return list(QUESTIONS)
    data = json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else data
    out: list[dict[str, Any]] = []
    for it in items:
        answer = it.get("answer")
        letter = _LETTERS[answer] if isinstance(answer, int) else str(answer).upper()
        out.append(
            {
                "q": it["question"],
                "options": it["options"],
                "answer": letter,
                "domain": it.get("domain", "general"),
            }
        )
    return out


_LEADING = re.compile(r"^\s*\(?([A-Da-d])\)?[.):,]?\b")
_ANSWER_IS = re.compile(r"answer\s*(?:is|:|=)?\s*\(?([A-Da-d])\)?", re.IGNORECASE)
_STANDALONE = re.compile(r"\b([A-Da-d])\b")


def build_prompt(question: dict[str, Any]) -> str:
    lines = [f"Question: {question['q']}", "Options:"]
    for letter, option in zip(_LETTERS, question["options"]):
        lines.append(f"{letter}. {option}")
    lines.append("Answer with only the single letter (A, B, C, or D) of the correct option.")
    return "\n".join(lines)


def extract_choice(text: str | None, options: list[str]) -> str | None:
    """Pick the A-D letter the model chose from its response, or match option text."""
    if not text:
        return None
    stripped = text.strip()
    if stripped.upper() in _LETTERS:
        return stripped.upper()
    match = _LEADING.match(stripped)
    if match:
        return match.group(1).upper()
    match = _ANSWER_IS.search(stripped)
    if match:
        return match.group(1).upper()
    lowered = stripped.lower()
    for letter, option in zip(_LETTERS, options):
        if option and option.strip().lower() in lowered:
            return letter
    match = _STANDALONE.search(stripped)
    if match:
        return match.group(1).upper()
    return None


def _letter_stats(
    samples: list[dict[str, Any]], accuracy: float | None, n_options: int = 4
) -> dict[str, Any]:
    """Chance-correction + letter-bias diagnostics for a scored multiple-choice set.

    - ``accuracy_cc``: reported accuracy rescaled so a uniform guesser (1/k) maps to 0 and a
      perfect scorer maps to 1: ``(acc - 1/k) / (1 - 1/k)``.
    - ``kappa``: Cohen's kappa (chance-corrected agreement) from the model's *actual* gold and
      predicted letter marginals, so it stays honest even under letter bias.
    - ``letter_gold`` / ``letter_pred``: per-letter shares, used to flag letter/position bias.
    """
    letters = _LETTERS[:n_options]
    valid = [s for s in samples if s.get("chosen")]
    n_valid = len(valid)
    base = 1.0 / n_options
    cc = (accuracy - base) / (1 - base) if accuracy is not None else None
    if n_valid:
        gold = Counter(s["gold"] for s in valid)
        pred = Counter(s["chosen"] for s in valid)
        p_o = sum(1 for s in valid if s.get("correct")) / n_valid
        p_e = sum((gold.get(L, 0) / n_valid) * (pred.get(L, 0) / n_valid) for L in letters)
        kappa = (p_o - p_e) / (1 - p_e) if p_e < 1.0 else 0.0
        letter_gold = {L: gold.get(L, 0) / n_valid for L in letters}
        letter_pred = {L: pred.get(L, 0) / n_valid for L in letters}
    else:
        kappa, letter_gold, letter_pred = None, {}, {}
    return {
        "accuracy_cc": cc,
        "kappa": kappa,
        "letter_gold": letter_gold,
        "letter_pred": letter_pred,
        "n_valid": n_valid,
    }


def evaluate_mcqa(
    base_url: str,
    model: str,
    *,
    questions: list[dict[str, Any]] | None = None,
    max_tokens: int = 32,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> dict[str, Any]:
    qs = list(questions) if questions is not None else list(QUESTIONS)
    correct = 0
    per_domain: dict[str, list[int]] = {}
    samples: list[dict[str, Any]] = []
    for question in qs:
        prompt = build_prompt(question)
        try:
            text = chat_text(
                base_url, model, prompt, max_tokens=max_tokens, temperature=temperature, timeout=timeout
            )
        except Exception as exc:  # noqa: BLE001 — one bad question should not abort the eval
            samples.append({"q": question["q"], "error": f"{type(exc).__name__}: {exc}", "gold": question["answer"], "correct": False})
            continue
        choice = extract_choice(text, question["options"])
        is_correct = choice == question["answer"]
        correct += int(is_correct)
        domain = str(question.get("domain", "general"))
        bucket = per_domain.setdefault(domain, [0, 0])
        bucket[0] += int(is_correct)
        bucket[1] += 1
        samples.append(
            {
                "q": question["q"],
                "chosen": choice,
                "gold": question["answer"],
                "correct": bool(is_correct),
                "text": text[:160],
            }
        )
    n = len(qs)
    accuracy = correct / n if n else None
    per_domain_acc = {d: c / t for d, (c, t) in per_domain.items() if t}
    stats = _letter_stats(samples, accuracy)
    return {
        "accuracy": accuracy,
        "accuracy_cc": stats["accuracy_cc"],
        "kappa": stats["kappa"],
        "letter_gold": stats["letter_gold"],
        "letter_pred": stats["letter_pred"],
        "n": n,
        "n_valid": stats["n_valid"],
        "correct": correct,
        "per_domain": per_domain_acc,
        "samples": samples,
    }
