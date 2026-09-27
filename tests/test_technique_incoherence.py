from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.techniques.quant_grid import VQLinear, quantize_linear
from isoquant.techniques.quantize_gptq import QuantizeGPTQ, gptq_group_linear
from isoquant.techniques.quantize_svdquant import QuantizeSVDQuant, svdquant_group_linear
from isoquant.techniques.quantize_vq import QuantizeVQ, vq_group_linear
from isoquant.types import EvalContext


def _lin(in_: int = 16, out_: int = 8, seed: int = 0) -> nn.Linear:
    torch.manual_seed(seed)
    return nn.Linear(in_, out_, bias=False)


def _x(in_: int = 16, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(9, in_, generator=g)


def _ctx(in_: int = 16) -> EvalContext:
    g = torch.Generator().manual_seed(0)
    return EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(64, in_, generator=g)})


# --- correctness: the incoherent forward must equal the original-basis weight, exactly ---


def test_gptq_hadamard_forward_invariant():
    lin, x = _lin(), _x()
    m = gptq_group_linear(lin, torch.randn(64, 16), 4, 4, 0.01, hadamard_block=16)
    assert m.hadamard_block == 16
    assert torch.allclose(m(x), x @ m.reconstructed_weight().T, atol=1e-5)


def test_svdquant_hadamard_forward_invariant():
    lin, x = _lin(), _x()
    m = svdquant_group_linear(lin, torch.randn(64, 16), 4, 4, 4, 0.01, hadamard_block=16)
    assert m.hadamard_block == 16
    assert torch.allclose(m(x), x @ m.reconstructed_weight().T, atol=1e-5)


def test_vq_hadamard_forward_invariant():
    lin, x = _lin(), _x()
    v = vq_group_linear(lin, 4, 32, 20, 0, hadamard_block=16)
    assert v.hadamard_block == 16
    assert torch.allclose(v(x), x @ v.reconstructed_weight().T, atol=1e-5)


# --- the incoherence mechanism, where it reliably helps: a per-row outlier grid ---


def _per_row_outlier_err(block: int, seed: int) -> float:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, 32, generator=g) * 0.3
    pos = torch.randint(0, 32, (64, 1), generator=g).squeeze(1)
    w[torch.arange(64), pos] *= 20.0  # one dominant outlier per row
    lin = nn.Linear(32, 64, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    m = quantize_linear(lin, 4, hadamard_block=block)  # IntLinear, per-row grid
    wq = m.reconstructed_weight()
    return float(((w - wq) ** 2).sum())


def test_incoherence_reduces_per_row_outlier_error():
    # Textbook QuaRot regime: a single per-row outlier inflates the per-row scale and blunts
    # the whole row. Block-Hadamard spreads it across columns so the grid stays fine.
    wins = sum(1 for seed in range(12) if _per_row_outlier_err(32, seed) < _per_row_outlier_err(0, seed))
    assert wins == 12  # reliably, not by chance


# --- wiring: the techniques expose hadamard_block and stay self-consistent ---


def test_technique_hadamard_wiring():
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = _lin()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    out = QuantizeGPTQ(bits=4, group_size=4, hadamard_block=16).apply(Tiny(), _ctx())
    assert out.fc.hadamard_block == 16
    assert torch.allclose(out.fc(_x()), _x() @ out.fc.reconstructed_weight().T, atol=1e-5)

    out2 = QuantizeSVDQuant(bits=4, group_size=4, rank=4, hadamard_block=16).apply(Tiny(), _ctx())
    assert out2.fc.hadamard_block == 16

    out3 = QuantizeVQ(sub_size=4, codebook_size=32, iters=12, hadamard_block=16).apply(Tiny(), _ctx())
    assert isinstance(out3.fc, VQLinear)
    assert out3.fc.hadamard_block == 16
    assert torch.allclose(out3.fc(_x()), _x() @ out3.fc.reconstructed_weight().T, atol=1e-5)
