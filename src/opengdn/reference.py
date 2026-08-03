"""Eager reference implementation of the gated-delta recurrence.

This module is intentionally simple. It is the numerical and autograd oracle
against which optimized implementations should be tested.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _check_same_device_dtype(*tensors: Tensor) -> None:
    first = tensors[0]
    for tensor in tensors[1:]:
        if tensor.device != first.device or tensor.dtype != first.dtype:
            raise ValueError("all inputs and state must share device and dtype")


def _validate_inputs(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor | None
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [batch, time, heads, dim]")
    if alpha.ndim != 3 or beta.ndim != 3:
        raise ValueError("alpha and beta must have shape [batch, time, heads]")
    if q.shape != k.shape:
        raise ValueError("q and k must have identical [batch, time, heads, key_dim] shape")
    batch, time, heads, key_dim = q.shape
    if time == 0:
        raise ValueError("time dimension must be non-empty")
    if v.shape[:3] != (batch, time, heads):
        raise ValueError("v must agree with q on batch, time, and heads")
    if alpha.shape != (batch, time, heads) or beta.shape != (batch, time, heads):
        raise ValueError("alpha and beta must agree with q on batch, time, and heads")
    value_dim = v.shape[-1]
    tensors = (q, k, v, alpha, beta) if state is None else (q, k, v, alpha, beta, state)
    _check_same_device_dtype(*tensors)
    if not q.is_floating_point():
        raise TypeError("gated_delta requires floating-point tensors")
    if state is not None and state.shape != (batch, heads, value_dim, key_dim):
        raise ValueError("state must have shape [batch, heads, value_dim, key_dim]")
    return batch, time, heads, key_dim, value_dim


def gated_delta(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run the gated-delta recurrence over a dense batch-first sequence.

    At each time step this computes
    ``S_t = alpha_t * (S_{t-1} - beta_t * (S_{t-1} k_t) k_t^T)
             + beta_t * v_t k_t^T`` and ``o_t = S_t q_t``.

    Gates are intentionally accepted as supplied so this primitive can test
    parameterizations other than the mixer's sigmoid defaults.
    """
    batch, time, heads, key_dim, value_dim = _validate_inputs(q, k, v, alpha, beta, state)
    del key_dim  # Shape validation records this dimension for state validation.
    if state is None:
        state = q.new_zeros((batch, heads, value_dim, q.shape[-1]))

    outputs: list[Tensor] = []
    for index in range(time):
        key = k[:, index]
        value = v[:, index]
        alpha_t = alpha[:, index].unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, index].unsqueeze(-1).unsqueeze(-1)

        retrieved = torch.matmul(state, key.unsqueeze(-1)).squeeze(-1)
        state = alpha_t * (state - beta_t * retrieved.unsqueeze(-1) * key.unsqueeze(-2))
        state = state + beta_t * value.unsqueeze(-1) * key.unsqueeze(-2)
        outputs.append(torch.matmul(state, q[:, index].unsqueeze(-1)).squeeze(-1))

    return torch.stack(outputs, dim=1), state
