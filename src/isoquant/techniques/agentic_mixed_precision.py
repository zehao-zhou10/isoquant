from __future__ import annotations

from typing import Any

import torch.nn as nn

from isoquant.agent.planner import (
    _fallback_plan,
    AgenticPlanner,
    CompressionPlan,
    plan_stats,
    resolve_plan,
)
from isoquant.agent.profile import RoleProfile, aggregate_roles, profile_model
from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import quantize_linear, set_submodule
from isoquant.types import EvalContext


@register("technique")
class AgenticMixedPrecision(Technique):
    """Agentic mixed precision: a served LLM plans per-role/per-tensor bits.

    The served model (e.g. ``Qwen 3.8 27B`` on llama-server) is the decision agent. It
    sees a compact per-role weight profile (outliers, kurtosis, dynamic range) and returns
    a JSON policy: which roles go int8, which stay int4, optional per-tensor overrides,
    and a rationale. The plan is validated, budget-clamped, then applied through the same
    ``quantize_linear`` grid as ``hybrid_q4`` — int8 where the agent says sensitive,
    int4+incoherence for the bulk, optional full-precision keeps.

    If the agent is unreachable or returns an unparseable plan, it degrades to the
    rule-based ``bits_for`` policy (int8 for recurrence + lm_head) so a run never fails
    on the planner.
    """

    name = "agentic_mixed_precision"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        agent_base_url: str = "http://127.0.0.1:8080",
        agent_model: str = "",
        int8_budget_frac: float = 0.15,
        default_bits: int = 4,
        incoherence: str = "hadamard",
        hadamard_block: int = 128,
        channel_alpha: float = 0.5,
        protect_output_gate: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_repair_rounds: int = 2,
        top_role_tensors: int = 2,
        plan_path: str | None = None,
        transport: Any = None,
    ) -> None:
        super().__init__(
            agent_base_url=agent_base_url,
            agent_model=agent_model,
            int8_budget_frac=int8_budget_frac,
            default_bits=default_bits,
            incoherence=incoherence,
            hadamard_block=hadamard_block,
            channel_alpha=channel_alpha,
            protect_output_gate=protect_output_gate,
            max_tokens=max_tokens,
            temperature=temperature,
            max_repair_rounds=max_repair_rounds,
            top_role_tensors=top_role_tensors,
            plan_path=plan_path,
        )
        if incoherence not in ("hadamard", "channel", "none"):
            raise ValueError("incoherence must be 'hadamard', 'channel', or 'none'")
        self.incoherence = incoherence
        self.hadamard_block = hadamard_block
        self.channel_alpha = channel_alpha
        self.protect_output_gate = protect_output_gate
        self.plan_path = plan_path
        self._transport = transport
        self.last_plan: CompressionPlan | None = None
        self.last_stats: dict[str, Any] = {}
        self.last_roles: list[RoleProfile] = []

    def _make_planner(self) -> AgenticPlanner:
        return AgenticPlanner(
            base_url=self.params.get("agent_base_url", "http://127.0.0.1:8080"),
            model=self.params.get("agent_model", ""),
            int8_budget_frac=self.params.get("int8_budget_frac", 0.15),
            default_bits=self.params.get("default_bits", 4),
            max_tokens=self.params.get("max_tokens", 1024),
            temperature=self.params.get("temperature", 0.0),
            max_repair_rounds=self.params.get("max_repair_rounds", 2),
            top_role_tensors=self.params.get("top_role_tensors", 2),
            transport=self._transport,
        )

    def _make_plan(self, roles: list[RoleProfile], tensor_names: set[str]) -> CompressionPlan:
        if self.plan_path:
            return CompressionPlan.from_file(self.plan_path)
        if self._transport is not None or self.params.get("agent_model"):
            return self._make_planner().plan(roles, tensor_names)
        return _fallback_plan(roles, "no agent configured (set agent_model or plan_path)")

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        named = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.Linear)
        ]
        if not named:
            raise RuntimeError("agentic_mixed_precision found no nn.Linear layers")

        profiles = profile_model(model)
        roles = aggregate_roles(profiles, top_k=self.params.get("top_role_tensors", 2))
        plan = self._make_plan(roles, {p.name for p in profiles})
        name_to_bits = resolve_plan(
            plan,
            profiles,
            self.params.get("int8_budget_frac", 0.15),
            protected={d.tensor for d in plan.overrides},
        )
        if self.protect_output_gate:
            for profile in profiles:
                if profile.role == "output_gate" and name_to_bits.get(profile.name) != 16:
                    name_to_bits[profile.name] = max(name_to_bits.get(profile.name, 4), 8)

        for name, module in named:
            bits = name_to_bits.get(name, plan.default_bits)
            if bits == 16:
                continue
            hadamard = (
                self.hadamard_block if bits == 4 and self.incoherence == "hadamard" else 0
            )
            alpha = self.channel_alpha if bits == 4 and self.incoherence == "channel" else 0.0
            set_submodule(model, name, quantize_linear(module, bits, hadamard_block=hadamard, channel_alpha=alpha))

        self.last_plan = plan
        self.last_roles = roles
        self.last_stats = plan_stats(name_to_bits, profiles)
        return model

    def describe(self) -> dict[str, Any]:
        data = super().describe()
        if self.last_plan is not None:
            data["plan"] = self.last_plan.to_dict()
            data["stats"] = self.last_stats
            data["session"] = {"transcript": self.last_plan.transcript}
        return data
