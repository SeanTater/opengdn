"""Chunkwise PyTorch implementation of the gated-delta recurrence.

This follows the extended WY decomposition in Yang et al. (2025). It is a
backend between the token-by-token reference loop and a future custom kernel:
tokens within each chunk are solved by batched matrix operations, while chunk
states remain sequential.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .reference import _validate_inputs, gated_delta


def gated_delta_chunkwise(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Run Gated Delta with a batched extended-WY solve inside each chunk.

    The output/state contract is identical to :func:`opengdn.gated_delta`.
    ``chunk_size`` only changes the evaluation strategy. The expected paper
    domain has ``alpha`` in ``(0, 1)``; an exact reference fallback handles a
    zero alpha because the reparameterization divides by cumulative alpha.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    batch, time, heads, key_dim, value_dim = _validate_inputs(q, k, v, alpha, beta, state)
    if torch.any(alpha == 0):
        return gated_delta(q, k, v, alpha, beta, state)
    if state is None:
        state = q.new_zeros((batch, heads, value_dim, key_dim))

    # torch.linalg.solve_triangular has no CUDA fp16/bf16 implementation. More
    # importantly, forming cumulative alpha in fp32 avoids premature bf16
    # underflow inside a chunk. The public result retains the input dtype.
    work_dtype = torch.float32 if q.dtype in {torch.float16, torch.bfloat16} else q.dtype
    for start in range(0, time, chunk_size):
        if torch.any(alpha[:, start : start + chunk_size].to(work_dtype).cumprod(dim=1) == 0):
            return gated_delta(q, k, v, alpha, beta, state)
    state = state.to(work_dtype)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    alpha, beta = alpha.transpose(1, 2), beta.transpose(1, 2)
    outputs: list[Tensor] = []
    for start in range(0, time, chunk_size):
        stop = min(start + chunk_size, time)
        q_chunk = q[:, :, start:stop].to(work_dtype)
        k_chunk = k[:, :, start:stop].to(work_dtype)
        v_chunk = v[:, :, start:stop].to(work_dtype)
        alpha_chunk = alpha[:, :, start:stop].to(work_dtype)
        beta_chunk = beta[:, :, start:stop].to(work_dtype)
        chunk_length = stop - start

        # Work with gamma_i / gamma_j decay ratios, never V / gamma. This is
        # the stable extended-WY form: all causal ratios are in [0, 1] for the
        # paper's alpha domain and so do not magnify BF16 values.
        gamma = alpha_chunk.cumprod(dim=-1)
        key_gram = torch.matmul(k_chunk, k_chunk.transpose(-1, -2))
        decay_ratio = gamma.unsqueeze(-1) / gamma.unsqueeze(-2)
        lower = torch.tril(decay_ratio * key_gram, diagonal=-1)
        eye = torch.eye(chunk_length, device=q.device, dtype=work_dtype)
        system = eye + beta_chunk.unsqueeze(-1) * lower

        # W and U carry gamma_i times the usual DeltaNet WY rows.
        rhs = torch.cat(
            (
                gamma.unsqueeze(-1) * beta_chunk.unsqueeze(-1) * k_chunk,
                beta_chunk.unsqueeze(-1) * v_chunk,
            ),
            dim=-1,
        )
        solution = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        w, u = solution[..., :key_dim], solution[..., key_dim:]

        # Row i of state_effect is u_i - S_0 w_i. The causal QK matmul
        # produces every within-chunk output without a token-wise loop.
        state_effect = u - torch.matmul(w, state.transpose(-1, -2))
        causal_scores = torch.tril(decay_ratio * torch.matmul(q_chunk, k_chunk.transpose(-1, -2)))
        outputs.append(
            gamma.unsqueeze(-1) * torch.matmul(q_chunk, state.transpose(-1, -2))
            + torch.matmul(causal_scores, state_effect)
        )
        end_decay = decay_ratio[..., -1, :]
        state = gamma[..., -1].unsqueeze(-1).unsqueeze(-1) * state
        state = state + torch.matmul((end_decay.unsqueeze(-1) * state_effect).transpose(-1, -2), k_chunk)

    return torch.cat(outputs, dim=2).transpose(1, 2).to(q.dtype), state.to(q.dtype)
