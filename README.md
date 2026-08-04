# OpenGDN

OpenGDN is a correctness-first, MIT-licensed PyTorch implementation of the
Gated Delta Network recurrence from [Yang et al. (ICLR 2025)](https://arxiv.org/abs/2412.06464).
It deliberately starts with a small eager reference implementation. That path
is the output and gradient oracle for future `torch.compile`, Triton, and CUDA
backends; it is not presented as a high-performance kernel.

## Install

```bash
uv sync --extra dev
```

## Core operator

```python
import torch
from opengdn import gated_delta

B, T, H, K, V = 2, 32, 4, 16, 16
q = torch.randn(B, T, H, K)
k = torch.randn(B, T, H, K)
v = torch.randn(B, T, H, V)
alpha = torch.sigmoid(torch.randn(B, T, H))
beta = torch.sigmoid(torch.randn(B, T, H))
output, final_state = gated_delta(q, k, v, alpha, beta)
```

`q` and `k` have shape `[batch, time, heads, key_dim]`, `v` has shape
`[batch, time, heads, value_dim]`, gates have shape `[batch, time, heads]`,
and the recurrent state has shape `[batch, heads, value_dim, key_dim]`.
Passing `final_state` as `state=` in the next call implements exact streaming
continuation. The state participates in autograd; call `state.detach()` at
your chosen truncated-BPTT boundary.

`gated_delta_chunkwise(..., chunk_size=64)` provides a second PyTorch backend
using the paper's extended-WY chunk decomposition. It has the same output and
gradient contract as `gated_delta`; the token-by-token function remains the
correctness oracle. It is an explicit slower opt-out; select it in the mixer with
`GatedDeltaMixer(..., backend="chunkwise", chunk_size=64)`.

`gated_delta_triton(...)` is the default mixer backend for CUDA/BF16 training, with the same
operator and streaming-state contract.  It targets contiguous inputs, a
64-token chunk, and key/value dimensions up to 512; `resolve_backend(...)`
reports whether that contract was selected or the exact chunkwise fallback ran.
Its native forward uses FP32 state arithmetic with BF16 public tensors. Its
first-order reverse is an exact 64-token extended-WY block VJP: it retains
FP32 chunk boundaries and recomputes compact 64x64 systems plus 64x(K+V)
solve factors, rather than retaining a token-state replay history. Higher-order
gradients replay the chunkwise PyTorch oracle.

For the d12 K=V=128 CUDA contract, 64-token reverse blocks compile with
Inductor by default and internal FP32 matrix products use TF32 tensor cores.
The fixed-shape Nanochat smoke also captures its training step in a CUDA graph
by default. Disable any of these only with the explicit `--no-*` smoke flags
or `OPENGDN_DISABLE_*` environment variables; OpenGDN emits a performance
warning when a slower path is selected.

## Mixer

```python
from opengdn import GatedDeltaMixer

mixer = GatedDeltaMixer(d_model=256, num_heads=4, conv_kernel_size=4)
x = torch.randn(2, 32, 256)
y, state = mixer(x, return_state=True)
```

The mixer follows the paper's stated topology: projected causal short
convolutions and SiLU for Q/K/V, L2-normalized Q/K, per-head alpha/beta gates,
RMS-normalized recurrent output, and a SiLU output gate. The paper omits the
exact Mamba2 alpha parameterization, so this implementation deliberately uses
documented defaults: `alpha = sigmoid(alpha_logits)` and
`beta = sigmoid(beta_logits)`.

## Scope

For exact mixer streaming, the returned `GatedDeltaMixerState` includes both
the recurrent state and causal-convolution histories. Its `.detach()` method
sets a truncated-BPTT boundary for all state tensors together.

v0.1 supports dense, equal-length batch-first sequences on CPU and CUDA. It
does not yet support ragged batches, reset masks, custom backward kernels, or
custom performance kernels. See `NOTICE` for attribution and licensing boundaries.

## Nanochat integration smoke test

The optional smoke harness leaves Nanochat unchanged, builds a tiny real
Nanochat `GPT`, substitutes each attention mixer with `GatedDeltaMixer`, and
trains a synthetic next-token task. It verifies finite loss, gradients through
the OpenGDN path, and a decreasing loss; it is not a language-model benchmark.

```bash
PYTHONPATH=src /media/sean-gallagher/26tb-external/ml/nanochat/.venv/bin/python \
  examples/nanochat_smoke.py --nanochat-root /media/sean-gallagher/26tb-external/ml/nanochat
```

To demonstrate literal training-set memorization rather than a simple
transition rule, use a fixed corpus of random token documents. The harness
also reports the loss after temporarily disabling the trained GDN mixers.

```bash
PYTHONPATH=src /media/sean-gallagher/26tb-external/ml/nanochat/.venv/bin/python \
  examples/nanochat_smoke.py --nanochat-root /media/sean-gallagher/26tb-external/ml/nanochat \
  --task fixed-corpus --documents 16 --steps 300
```

## Directional CUDA baseline

Profile either PyTorch backend at a Nanochat-relevant 768-wide, 6-head,
128-dimensional-head shape. This is deliberately a contention-sensitive
baseline, not a performance claim.

```bash
uv run --extra dev python benchmarks/profile_reference.py
uv run --extra dev python benchmarks/profile_reference.py --backend chunkwise
uv run --extra dev python benchmarks/profile_reference.py --backend chunkwise --compile
uv run --extra triton --extra dev python benchmarks/profile_reference.py --backend triton
```
