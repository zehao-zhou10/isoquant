from isoquant.techniques import (  # noqa: F401
    agentic_mixed_precision,
    bitsandbytes_4bit,
    block_hadamard,
    channel_scales,
    half_precision,
    hybrid_q4,
    identity,
    llama_model,
    lowrank_denoise,
    pipeline,
    protect_gates,
    prune_ffn,
    prune_magnitude,
    quantize_dynamic,
    quantize_lowrank,
    spectral_energy,
    torchao_int8,
)
from isoquant.techniques.base import Technique

__all__ = ["Technique"]
