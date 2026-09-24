# Isoquant

Research harness for LLM transformations that **raise intelligence density** — intelligence per unit substrate (PrismML-style), not just "intelligence per dollar."

The goal is to push the **intelligence-density frontier** outward. A transformation wins by raising density, which it can do in two ways (or both):

| Class | What it does | Examples |
| --- | --- | --- |
| **Compressive** | Shrink substrate at ~constant intelligence | quantize (Q4 / K-quant), prune, low-rank (SVD) |
| **Improving / editing** | Raise intelligence at ~constant substrate | weight surgery, targeted layer/head replacement, denoising |

Both are first-class. The harness scores whatever you produce against the reference point and reports **`density`** as the headline number.

## The model

`Qwen 3.8 27B` — a **hybrid-attention, multimodal** dense model (27B), *not* a plain Transformer:

- **64 layers**: 48 **linear-attention (SSM)** layers + 16 **full softmax-attention** layers (every 4th).
- **GQA** full attention (24 Q / 4 KV heads), **RoPE** with partial rotary + mRope, **SwiGLU** MLPs, **RMSNorm** (pre-norm), vocab 248,320, 262K context.
- Linear-attention layers keep a **float32 recurrent state** (not a KV cache) — it's a live accumulator, so rounding it drifts over long sequences. Both quantization *and* editing must treat it as state, not a static weight.

This is the opening: Q4_K_M was designed around *softmax* KV caches, so a transform that handles the SSM state carefully has room to beat it on density.

## Workflow

```
BF16 on disk (transform input only — never served)
    │
    └─► Your transform (compressive AND/OR improving) ──► candidate GGUF
                                                            │
                                                            ├─► vs Q4_K_M on llama-server (reference point)
                                                            └─► higher density than the reference?
```

| Asset | Role |
| --- | --- |
| `BF16/*.gguf` on disk | Input to your transform pipeline (read weights, write new GGUF) |
| `Qwen 3.8 27B` (Q4_K_M) on llama-server | Chat assistant + isoquant **reference point** to beat on density |
| Your candidate GGUF | What isoquant scores on llama-server |

BF16 is **not** loaded into VRAM for benchmarking. Isoquant only hits llama-server for served models (Q4 reference + your candidates).

## Quick start

```bash
pip install -e ".[dev]"
isoquant run configs/qwen38_llama.yaml
```

## Config

```yaml
task:
  name: llama_server
  base_url: http://127.0.0.1:8080
  transform_source: C:\...\BF16\Qwen3.8-27B-BF16-00001-of-00002.gguf  # on disk only
  reference_model: "Qwen 3.8 27B"

techniques:
  - name: llama_model
    model: "Qwen 3.8 27B"
    role: reference
  - name: llama_model
    model: Qwen3.8-27B-my-method
    role: candidate
```

`quality_ret` and `ratio` are relative to **Q4_K_M**, not BF16. **`density = quality_ret × ratio`** is the headline: a candidate can win by being smaller (`ratio` > 1), smarter (`quality_ret` > 1), or both.

## Metrics

| Question | Metric |
| --- | --- |
| Is the candidate smarter per byte than Q4? | **`density`** = `quality_ret × ratio` (the headline; **> 1.0 wins**) |
| Does the candidate match Q4 quality? | `quality_ret` vs reference |
| Is it smaller / faster than Q4? | size, tok/s, latency, `ratio` |
| Where does it sit on the frontier? | Pareto position in `summary.md` |
| Did the in-process transform drift? | `kl` (PyTorch path only) |

## Project layout

```
configs/qwen38_llama*.yaml
src/isoquant/
```
