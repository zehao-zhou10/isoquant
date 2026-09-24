from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from isoquant.agent.profile import RoleProfile, TensorProfile
from isoquant.backend.llama_client import chat_completion

_ALLOWED_BITS = (4, 8, 16)
_TRANSPORT = Callable[[str, int, float], str]


@dataclass
class TensorDecision:
    tensor: str
    bits: int
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompressionPlan:
    """A resolved, budget-aware mixed-precision policy (per role + per tensor)."""

    default_bits: int = 4
    role_bits: dict[str, int] = field(default_factory=dict)
    overrides: list[TensorDecision] = field(default_factory=list)
    policy: str = ""
    source: str = "fallback"
    n_repair_rounds: int = 0
    note: str = ""
    transcript: list[dict[str, Any]] = field(default_factory=list)

    def bits_for(self, name: str, role: str) -> int:
        for decision in self.overrides:
            if decision.tensor == name:
                return decision.bits
        if role in self.role_bits:
            return self.role_bits[role]
        return self.default_bits

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_bits": self.default_bits,
            "role_bits": dict(self.role_bits),
            "overrides": [d.to_dict() for d in self.overrides],
            "policy": self.policy,
            "source": self.source,
            "n_repair_rounds": self.n_repair_rounds,
            "note": self.note,
        }

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        source: str = "agent",
        n_repair_rounds: int = 0,
        transcript: list[dict[str, Any]] | None = None,
    ) -> "CompressionPlan":
        default_bits = int(payload.get("default_bits", 4))
        role_bits = {str(k): int(v) for k, v in (payload.get("role_bits") or {}).items()}
        overrides = [
            TensorDecision(
                tensor=str(d.get("tensor", "")),
                bits=int(d.get("bits", default_bits)),
                rationale=str(d.get("rationale", "")),
            )
            for d in (payload.get("overrides") or [])
            if d.get("tensor")
        ]
        return cls(
            default_bits=default_bits,
            role_bits=role_bits,
            overrides=overrides,
            policy=str(payload.get("policy", "")),
            source=source,
            n_repair_rounds=n_repair_rounds,
            transcript=list(transcript or []),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "CompressionPlan":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(data, source="file")


def _extract_json(text: str) -> dict[str, Any] | None:
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        data = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _validate(payload: dict[str, Any], known_roles: set[str], known_tensors: set[str]) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload is not a JSON object"]
    if "default_bits" in payload and int(payload["default_bits"]) not in _ALLOWED_BITS:
        errors.append(f"default_bits must be one of {_ALLOWED_BITS}")
    role_bits = payload.get("role_bits") or {}
    if not isinstance(role_bits, dict):
        errors.append("role_bits must be an object")
    else:
        for role, bits in role_bits.items():
            if role not in known_roles:
                errors.append(f"unknown role {role!r}")
            try:
                if int(bits) not in _ALLOWED_BITS:
                    errors.append(f"role {role!r} bits {bits!r} not in {_ALLOWED_BITS}")
            except (TypeError, ValueError):
                errors.append(f"role {role!r} bits must be an int")
    overrides = payload.get("overrides") or []
    if not isinstance(overrides, list):
        errors.append("overrides must be a list")
    else:
        for index, decision in enumerate(overrides):
            tensor = decision.get("tensor")
            bits = decision.get("bits")
            if not tensor:
                errors.append(f"overrides[{index}].tensor is required")
                continue
            if tensor not in known_tensors and tensor not in known_roles:
                errors.append(f"overrides[{index}] tensor {tensor!r} is neither a known tensor nor role")
            try:
                if int(bits) not in _ALLOWED_BITS:
                    errors.append(f"overrides[{index}] bits {bits!r} not in {_ALLOWED_BITS}")
            except (TypeError, ValueError):
                errors.append(f"overrides[{index}] bits must be an int")
    return errors


def _fallback_plan(role_profiles: list[RoleProfile], note: str) -> CompressionPlan:
    """Rule-based policy: protect the recurrent state + logits, quantize the bulk to int4."""
    role_bits: dict[str, int] = {}
    for role in {r.role for r in role_profiles}:
        role_bits[role] = 8 if role in {"recurrence", "lm_head"} else 4
    return CompressionPlan(
        default_bits=4,
        role_bits=role_bits,
        policy="fallback: int8 for recurrence + lm_head, int4 elsewhere (agent unavailable)",
        source="fallback",
        note=note,
    )


class AgenticPlanner:
    """Ask a served LLM to plan mixed precision from a weight profile, then validate + clamp."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "",
        int8_budget_frac: float = 0.15,
        default_bits: int = 4,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_repair_rounds: int = 2,
        top_role_tensors: int = 2,
        transport: _TRANSPORT | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.int8_budget_frac = float(int8_budget_frac)
        self.default_bits = int(default_bits)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.max_repair_rounds = max(0, int(max_repair_rounds))
        self.top_role_tensors = int(top_role_tensors)
        self._transport = transport

    def _call(self, prompt: str) -> str:
        if self._transport is not None:
            return self._transport(prompt, self.max_tokens, self.temperature)
        response = chat_completion(
            self.base_url,
            self.model,
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response["choices"][0]["message"]["content"]

    def _prompt(self, role_profiles: list[RoleProfile], repair_note: str = "") -> str:
        from isoquant.agent.profile import prompt_payload

        budget = f"{self.int8_budget_frac:.2f}"
        lines = [
            "You are an expert quantization planner. Decide a mixed-precision policy from weight "
            "measurements so the model stays accurate while keeping the int8 budget small.",
            "",
            "Rules:",
            "- Allowed bit-widths: 4 (int4), 8 (int8), 16 (keep full precision, use sparingly).",
            f"- Int8 budget: at most {budget} (i.e. {int(self.int8_budget_frac * 100)}%) of the linear "
            "parameters may be int8.",
            "- Use 8 where the tensor is sensitive: high outlier_ratio, high kurtosis, large "
            "dynamic_range, or it feeds the recurrent state or the logits.",
            "- Use 4 for the low-sensitivity bulk. You may keep a single critical tensor at 16 if needed.",
            "- Decide per role, and add per-tensor overrides (by exact name) only where they differ.",
            "- Respond with ONLY a JSON object. No prose, no markdown, no code fences.",
            "",
            "Per-role weight measurements:",
            prompt_payload(role_profiles),
            "",
            "Output exactly this schema:",
            '{',
            '  "policy": "<= 25 words: your overall strategy",',
            '  "default_bits": 4,',
            '  "role_bits": {"<role>": 4 | 8 | 16, ...},',
            '  "overrides": [ {"tensor": "<exact name>", "bits": 4 | 8 | 16, "rationale": "<= 15 words"} ],',
            "}",
        ]
        if repair_note:
            lines.extend(
                [
                    "",
                    "Your previous response was invalid. Fix these problems and return ONLY the JSON object:",
                    repair_note,
                ]
            )
        return "\n".join(lines)

    def plan(
        self,
        role_profiles: list[RoleProfile],
        tensor_names: set[str] | None = None,
    ) -> CompressionPlan:
        known_roles = {r.role for r in role_profiles}
        known_tensors = tensor_names or set()
        transcript: list[dict[str, Any]] = []
        last_error = "agent was not queried"
        for attempt in range(self.max_repair_rounds + 1):
            repair_note = ""
            if attempt > 0:
                repair_note = last_error
            prompt = self._prompt(role_profiles, repair_note)
            try:
                text = self._call(prompt)
            except Exception as exc:  # noqa: BLE001 — any transport/parse failure falls back
                transcript.append({"attempt": attempt, "error": str(exc)})
                return _fallback_plan(role_profiles, f"agent unavailable: {exc}")
            transcript.append({"attempt": attempt, "response": text})
            payload = _extract_json(text)
            if payload is None:
                last_error = "no JSON object found in the agent response"
                continue
            errors = _validate(payload, known_roles, known_tensors)
            if errors:
                last_error = "; ".join(errors[:8])
                continue
            return CompressionPlan.from_payload(
                payload,
                source="agent",
                n_repair_rounds=attempt,
                transcript=transcript,
            )
        return _fallback_plan(role_profiles, last_error)


def resolve_plan(
    plan: CompressionPlan,
    profiles: list[TensorProfile],
    int8_budget_frac: float,
    protected: set[str] | None = None,
) -> dict[str, int]:
    """Resolve per-tensor bits, then trim int8 to fit the budget.

    Explicit overrides are honored first: the budget only trims the role-level int8
    promotions, and among those it demotes the lowest-sensitivity tensors first.
    """
    protected = protected or set()
    name_to_bits = {p.name: plan.bits_for(p.name, p.role) for p in profiles}
    total = sum(p.n_params for p in profiles)
    if total <= 0:
        return name_to_bits

    def int8_params() -> int:
        return sum(p.n_params for p in profiles if name_to_bits.get(p.name) == 8)

    over = int8_params() - int8_budget_frac * total
    if over <= 0:
        return name_to_bits

    candidates = sorted(
        (p for p in profiles if name_to_bits.get(p.name) == 8),
        key=lambda p: (p.name in protected, p.score),
    )
    for profile in candidates:
        if over <= 0:
            break
        name_to_bits[profile.name] = 4
        over -= profile.n_params
    return name_to_bits


def plan_stats(name_to_bits: dict[str, int], profiles: list[TensorProfile]) -> dict[str, Any]:
    total = sum(p.n_params for p in profiles) or 1
    by_bits: dict[int, int] = {}
    for profile in profiles:
        bits = name_to_bits.get(profile.name, 4)
        by_bits[bits] = by_bits.get(bits, 0) + profile.n_params
    return {
        "total_linear_params": total,
        "params_by_bits": {str(k): v for k, v in sorted(by_bits.items())},
        "int8_frac": by_bits.get(8, 0) / total,
        "full_precision_frac": by_bits.get(16, 0) / total,
    }
