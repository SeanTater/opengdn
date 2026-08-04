"""Paper-topology Gated Delta Network token mixer built on the reference path."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chunkwise import gated_delta_chunkwise
from .reference import gated_delta
from .triton import OpenGDNPerformanceWarning, gated_delta_triton


@dataclass(frozen=True)
class GatedDeltaMixerState:
    """State needed for exact mixer continuation across arbitrary chunks.

    ``recurrent`` is the public core-operator state. The three caches retain
    the preceding ``conv_kernel_size - 1`` projected channels for the causal
    Q/K/V convolutions.
    """

    recurrent: Tensor
    q_conv: Tensor
    k_conv: Tensor
    v_conv: Tensor

    def detach(self) -> "GatedDeltaMixerState":
        """Detach all state tensors for a caller-selected BPTT boundary."""
        return GatedDeltaMixerState(
            self.recurrent.detach(), self.q_conv.detach(), self.k_conv.detach(), self.v_conv.detach()
        )


class RMSNorm(nn.Module):
    """Minimal RMS normalization that is stable across supported PyTorch 2.x releases."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class _CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("conv_kernel_size must be at least 1")
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels)

    def forward(self, x: Tensor, cache: Tensor | None = None) -> tuple[Tensor, Tensor]:
        # Conv1d is cross-correlation. A zero cache makes the first call causal;
        # retaining the tail makes every subsequent chunk exactly continuous.
        x = x.transpose(1, 2)
        batch, channels, _ = x.shape
        cache_length = self.kernel_size - 1
        if cache is None:
            cache = x.new_zeros((batch, channels, cache_length))
        if cache.shape != (batch, channels, cache_length):
            raise ValueError("convolution cache has incompatible shape")
        if cache.device != x.device or cache.dtype != x.dtype:
            raise ValueError("convolution cache must share input device and dtype")
        combined = torch.cat((cache, x), dim=-1)
        output = self.conv(combined).transpose(1, 2)
        next_cache = combined[..., -cache_length:] if cache_length else combined[..., :0]
        return output, next_cache


class GatedDeltaMixer(nn.Module):
    """A reusable Gated Delta Network mixer with explicit recurrent state.

    The module has no residual or pre/post layer-norm policy. Those belong to a
    host model block and keeping them outside makes this mixer reusable.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        head_dim: int | None = None,
        conv_kernel_size: int = 4,
        norm_eps: float = 1e-6,
        backend: str = "triton",
        chunk_size: int = 64,
        checkpoint_interval: int = 4,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0:
            raise ValueError("d_model and num_heads must be positive")
        if head_dim is None:
            if d_model % num_heads:
                raise ValueError("d_model must be divisible by num_heads when head_dim is omitted")
            head_dim = d_model // num_heads
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")
        if backend not in {"reference", "chunkwise", "triton"}:
            raise ValueError("backend must be 'reference', 'chunkwise', or 'triton'")
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1")
        if backend != "triton":
            warnings.warn(
                f"OpenGDN backend={backend!r} is the slower explicit opt-out; use backend='triton' for the default CUDA path.",
                OpenGDNPerformanceWarning,
                stacklevel=2,
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.backend = backend
        self.chunk_size = chunk_size
        self.checkpoint_interval = checkpoint_interval
        inner_dim = num_heads * head_dim
        self.q_proj = nn.Linear(d_model, inner_dim)
        self.k_proj = nn.Linear(d_model, inner_dim)
        self.v_proj = nn.Linear(d_model, inner_dim)
        self.alpha_proj = nn.Linear(d_model, num_heads)
        self.beta_proj = nn.Linear(d_model, num_heads)
        self.gate_proj = nn.Linear(d_model, inner_dim)
        self.q_conv = _CausalDepthwiseConv1d(inner_dim, conv_kernel_size)
        self.k_conv = _CausalDepthwiseConv1d(inner_dim, conv_kernel_size)
        self.v_conv = _CausalDepthwiseConv1d(inner_dim, conv_kernel_size)
        self.output_norm = RMSNorm(inner_dim, eps=norm_eps)
        self.out_proj = nn.Linear(inner_dim, d_model)

    def forward(
        self, x: Tensor, state: GatedDeltaMixerState | None = None, *, return_state: bool = False
    ) -> Tensor | tuple[Tensor, GatedDeltaMixerState]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, d_model]")
        if x.shape[-1] != self.d_model:
            raise ValueError(f"x has d_model={x.shape[-1]}, expected {self.d_model}")
        if not x.is_floating_point():
            raise TypeError("GatedDeltaMixer requires a floating-point input")

        batch, time, _ = x.shape
        inner_dim = self.num_heads * self.head_dim
        if state is not None and not isinstance(state, GatedDeltaMixerState):
            raise TypeError("state must be GatedDeltaMixerState or None")
        # Conv1d returns a time/channel transpose view.  The strict Triton
        # contract deliberately rejects arbitrary strides, so materialize the
        # three core inputs here rather than silently falling back after the
        # projection/conv work has already happened.
        reshape = lambda tensor: tensor.reshape(batch, time, self.num_heads, self.head_dim)
        q_raw, q_cache = self.q_conv(self.q_proj(x), None if state is None else state.q_conv)
        k_raw, k_cache = self.k_conv(self.k_proj(x), None if state is None else state.k_conv)
        v_raw, v_cache = self.v_conv(self.v_proj(x), None if state is None else state.v_conv)
        q = F.normalize(F.silu(q_raw), p=2.0, dim=-1)
        k = F.normalize(F.silu(k_raw), p=2.0, dim=-1)
        v = F.silu(v_raw)
        alpha = torch.sigmoid(self.alpha_proj(x))
        beta = torch.sigmoid(self.beta_proj(x))
        recurrence = {
            "reference": gated_delta,
            "chunkwise": gated_delta_chunkwise,
            "triton": gated_delta_triton,
        }[self.backend]
        kwargs = {} if self.backend == "reference" else {"chunk_size": self.chunk_size}
        if self.backend == "triton":
            kwargs["checkpoint_interval"] = self.checkpoint_interval
        q_core, k_core, v_core = reshape(q), reshape(k), reshape(v)
        if self.backend == "triton":
            q_core, k_core, v_core = q_core.contiguous(), k_core.contiguous(), v_core.contiguous()
            alpha, beta = alpha.contiguous(), beta.contiguous()
        output, recurrent = recurrence(q_core, k_core, v_core, alpha, beta, None if state is None else state.recurrent, **kwargs)
        output = output.reshape(batch, time, inner_dim)
        output = self.output_norm(output) * F.silu(self.gate_proj(x))
        output = self.out_proj(output)
        final_state = GatedDeltaMixerState(recurrent, q_cache, k_cache, v_cache)
        return (output, final_state) if return_state else output
