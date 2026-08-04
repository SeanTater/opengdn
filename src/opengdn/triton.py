"""Opt-in CUDA entry point for the Gated Delta Triton backend.

The implementation has two deliberately small kernel phases:

* **forward** assigns each program a tile of V rows and advances it through a
  64-token causal chunk;
* **blocked backward** re-expresses a complete 64-token chunk with the
  extended-WY system and applies its VJP.  It stores chunk boundaries, not a
  token-by-token ``V x K`` state tape.

All state arithmetic and gradient accumulation is FP32; public tensors remain
BF16. Unsupported inputs take the existing chunkwise PyTorch path, and
higher-order derivatives deliberately replay that path rather than pretending
the first-order custom path is differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
import os
import warnings

import torch
from torch import Tensor

from .chunkwise import gated_delta_chunkwise
from .reference import _validate_inputs

try:  # Keep importing opengdn usable on CPU-only installations.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised by resolution tests.
    triton = None
    tl = None


class OpenGDNPerformanceWarning(RuntimeWarning):
    """The requested invocation bypassed the normally enabled fast path."""


def _compiled_block_vjp_enabled() -> bool:
    """The 64-token CUDA VJP is compiled unless explicitly disabled."""
    return os.environ.get("OPENGDN_DISABLE_FAST_PATH") != "1" and os.environ.get("OPENGDN_DISABLE_COMPILED_BLOCK_VJP") != "1"


def _warn_slow_path(message: str) -> None:
    if os.environ.get("OPENGDN_SILENCE_PERFORMANCE_WARNINGS") != "1":
        warnings.warn(message, OpenGDNPerformanceWarning, stacklevel=3)


def _d12_fast_shape(q: Tensor, v: Tensor) -> bool:
    return q.device.type == "cuda" and q.dtype == torch.bfloat16 and q.shape[-1] == v.shape[-1] == 128


def _configure_d12_fast_path(q: Tensor, v: Tensor, time: int) -> None:
    """Enable the measured d12 defaults and make every slower choice visible."""
    if not _d12_fast_shape(q, v):
        _warn_slow_path(
            "OpenGDN Triton is running outside the d12 K=V=128 fast path; "
            "expect substantially lower backward throughput."
        )
        return
    if _compiled_block_vjp_enabled():
        if os.environ.get("OPENGDN_DISABLE_TF32") == "1" or os.environ.get("OPENGDN_DISABLE_FAST_PATH") == "1":
            _warn_slow_path("OpenGDN d12 TF32 acceleration was disabled; FP32 matrix products will be slower.")
        else:
            torch.set_float32_matmul_precision("high")
    else:
        _warn_slow_path(
            "OpenGDN compiled d12 block VJP was disabled; set neither OPENGDN_DISABLE_FAST_PATH "
            "nor OPENGDN_DISABLE_COMPILED_BLOCK_VJP to restore the fast default."
        )
    if time % 64:
        _warn_slow_path("OpenGDN d12 tail tokens use the analytic fallback; pad sequence length to a multiple of 64 for peak speed.")


if triton is not None:

    @triton.jit
    # One program owns a small block of value rows for one (batch, head).
    # The rows are independent conditioned on K, so this is race-free while
    # retaining the token order inside the fixed-size chunk.
    def _forward_kernel(q, k, v, alpha, beta, state_in, state_out, output, total_time, start_index,
                        B: tl.constexpr, T: tl.constexpr,
                        H: tl.constexpr, V: tl.constexpr, K: tl.constexpr, BLOCK_V: tl.constexpr,
                        BLOCK_K: tl.constexpr):
        pid = tl.program_id(0)
        tiles_v = tl.cdiv(V, BLOCK_V)
        b = pid // (H * tiles_v)
        remainder = pid - b * H * tiles_v
        h = remainder // tiles_v
        v_base = (remainder - h * tiles_v) * BLOCK_V
        rows = v_base + tl.arange(0, BLOCK_V)
        cols = tl.arange(0, BLOCK_K)
        valid = (rows[:, None] < V) & (cols[None, :] < K)
        state_base = ((b * H + h) * V + rows[:, None]) * K + cols[None, :]
        s = tl.load(state_in + state_base, mask=valid, other=0.0).to(tl.float32)
        for t in range(0, T):
            sequence_base = (b * total_time + start_index + t) * H + h
            key = tl.load(k + sequence_base * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            query = tl.load(q + sequence_base * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            value = tl.load(v + sequence_base * V + rows, mask=rows < V, other=0.0).to(tl.float32)
            a = tl.load(alpha + sequence_base).to(tl.float32)
            be = tl.load(beta + sequence_base).to(tl.float32)
            # r = S k, then S <- a (S - b r k^T) + b v k^T.
            retrieved = tl.sum(s * key[None, :], axis=1)
            s = a * (s - be * retrieved[:, None] * key[None, :]) + be * value[:, None] * key[None, :]
            result = tl.sum(s * query[None, :], axis=1)
            tl.store(output + sequence_base * V + rows, result, mask=rows < V)
        tl.store(state_out + state_base, s, mask=valid)


    @triton.jit
    def _wy_log_decay_kernel(alpha, log_gamma, STRIDE_B, STRIDE_T, H: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // H
        h = pid - b * H
        running = 0.0
        for row in tl.static_range(0, 64):
            running += tl.log(tl.load(alpha + b * STRIDE_B + row * STRIDE_T + h).to(tl.float32))
            tl.store(log_gamma + pid * 64 + row, running)


    @triton.jit
    def _wy_system16_kernel(k, beta, log_gamma, system, K_STRIDE_B: tl.constexpr,
                            K_STRIDE_T: tl.constexpr, BETA_STRIDE_B: tl.constexpr,
                            BETA_STRIDE_T: tl.constexpr, H: tl.constexpr):
        """16x16 d12 WY system tiles; tensor strides remain tensor-specific."""
        pid = tl.program_id(0)
        block = pid // 16
        tile = pid - block * 16
        rows = (tile // 4) * 16 + tl.arange(0, 16)
        cols = (tile - (tile // 4) * 4) * 16 + tl.arange(0, 16)
        b = block // H
        h = block - b * H
        gram = tl.zeros((16, 16), tl.float32)
        for offset in tl.static_range(0, 128, 16):
            dims = offset + tl.arange(0, 16)
            kr = tl.load(k + b * K_STRIDE_B + rows[:, None] * K_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
            kc = tl.load(k + b * K_STRIDE_B + cols[:, None] * K_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
            gram += tl.sum(kr[:, None, :] * kc[None, :, :], axis=2)
        lr = tl.load(log_gamma + block * 64 + rows)
        lc = tl.load(log_gamma + block * 64 + cols)
        ratio = tl.exp(tl.minimum(lr[:, None] - lc[None, :], 0.0))
        be = tl.load(beta + b * BETA_STRIDE_B + rows * BETA_STRIDE_T + h).to(tl.float32)
        lower = tl.where(rows[:, None] > cols[None, :], ratio * gram, 0.0)
        result = tl.where(rows[:, None] == cols[None, :], 1.0, be[:, None] * lower)
        tl.store(system + (block * 64 + rows[:, None]) * 64 + cols[None, :], result)


    @triton.jit
    def _wy_setup_rhs16_kernel(k, v, beta, log_gamma, system, rhs,
                               K_STRIDE_B: tl.constexpr, K_STRIDE_T: tl.constexpr,
                               V_STRIDE_B: tl.constexpr, V_STRIDE_T: tl.constexpr,
                               BETA_STRIDE_B: tl.constexpr, BETA_STRIDE_T: tl.constexpr,
                               H: tl.constexpr):
        """Fused d12 WY-system and 64x256 RHS tiles (one launch per block set)."""
        pid = tl.program_id(0)
        block = pid // 64
        tile = pid - block * 64
        b = block // H
        h = block - b * H

        # The 16 WY-system tiles are computed by the first RHS row group;
        # masked stores avoid races while all 64 programs also produce RHS.
        sys_tile = tile % 16
        sys_rows = (sys_tile // 4) * 16 + tl.arange(0, 16)
        sys_cols = (sys_tile - (sys_tile // 4) * 4) * 16 + tl.arange(0, 16)
        gram = tl.zeros((16, 16), tl.float32)
        for offset in tl.static_range(0, 128, 16):
            dims = offset + tl.arange(0, 16)
            kr = tl.load(k + b * K_STRIDE_B + sys_rows[:, None] * K_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
            kc = tl.load(k + b * K_STRIDE_B + sys_cols[:, None] * K_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
            gram += tl.sum(kr[:, None, :] * kc[None, :, :], axis=2)
        lr = tl.load(log_gamma + block * 64 + sys_rows)
        lc = tl.load(log_gamma + block * 64 + sys_cols)
        ratio = tl.exp(tl.minimum(lr[:, None] - lc[None, :], 0.0))
        system_beta = tl.load(beta + b * BETA_STRIDE_B + sys_rows * BETA_STRIDE_T + h).to(tl.float32)
        lower = tl.where(sys_rows[:, None] > sys_cols[None, :], ratio * gram, 0.0)
        system_value = tl.where(sys_rows[:, None] == sys_cols[None, :], 1.0, system_beta[:, None] * lower)
        tl.store(system + (block * 64 + sys_rows[:, None]) * 64 + sys_cols[None, :], system_value, mask=tile < 16)

        rhs_rows = (tile // 16) * 16 + tl.arange(0, 16)
        rhs_cols = (tile % 16) * 16 + tl.arange(0, 16)
        gamma = tl.exp(tl.load(log_gamma + block * 64 + rhs_rows))
        rhs_beta = tl.load(beta + b * BETA_STRIDE_B + rhs_rows * BETA_STRIDE_T + h).to(tl.float32)
        is_key = rhs_cols[None, :] < 128
        key = tl.load(k + b * K_STRIDE_B + rhs_rows[:, None] * K_STRIDE_T + h * 128 + rhs_cols[None, :],
                      mask=is_key, other=0.0).to(tl.float32)
        value = tl.load(v + b * V_STRIDE_B + rhs_rows[:, None] * V_STRIDE_T + h * 128 + (rhs_cols[None, :] - 128),
                        mask=~is_key, other=0.0).to(tl.float32)
        rhs_value = tl.where(is_key, gamma[:, None] * rhs_beta[:, None] * key, rhs_beta[:, None] * value)
        tl.store(rhs + (block * 64 + rhs_rows[:, None]) * 256 + rhs_cols[None, :], rhs_value)


    @triton.jit
    def _wy_gate_vjp64_kernel(d_gamma, d_ratios, gamma, ratios, alpha, d_alpha):
        """Fuse ratio/log-cumulative-product VJP for one 64-token B/H block."""
        block = tl.program_id(0)
        rows = tl.arange(0, 64)
        cols = tl.arange(0, 64)
        dg = tl.load(d_gamma + block * 64 + rows).to(tl.float32)
        ga = tl.load(gamma + block * 64 + rows).to(tl.float32)
        a = tl.load(alpha + block * 64 + rows).to(tl.float32)
        dr = tl.load(d_ratios + (block * 64 + rows[:, None]) * 64 + cols[None, :]).to(tl.float32)
        ra = tl.load(ratios + (block * 64 + rows[:, None]) * 64 + cols[None, :]).to(tl.float32)
        term = dr * ra
        d_log = dg * ga + tl.sum(term, axis=1) - tl.sum(term, axis=0)
        d_log_alpha = tl.sum(tl.where(cols[None, :] >= rows[:, None], d_log[None, :], 0.0), axis=1)
        tl.store(d_alpha + block * 64 + rows, d_log_alpha / a)


    @triton.jit
    def _wy_rhs_vjp16_kernel(d_rhs, gamma, beta, k, v, d_gamma, d_beta, d_k, d_v,
                             K_STRIDE_B: tl.constexpr, K_STRIDE_T: tl.constexpr,
                             V_STRIDE_B: tl.constexpr, V_STRIDE_T: tl.constexpr,
                             H: tl.constexpr):
        """Fuse RHS-factor adjoints for a 16x16 d12 tile."""
        pid = tl.program_id(0)
        block = pid // 16
        tile = pid - block * 16
        rows = (tile // 4) * 16 + tl.arange(0, 16)
        dims = (tile - (tile // 4) * 4) * 32 + tl.arange(0, 32)
        b = block // H
        h = block - b * H
        dxk = tl.load(d_rhs + (block * 64 + rows[:, None]) * 256 + dims[None, :]).to(tl.float32)
        dxv = tl.load(d_rhs + (block * 64 + rows[:, None]) * 256 + 128 + dims[None, :]).to(tl.float32)
        ga = tl.load(gamma + block * 64 + rows).to(tl.float32)
        be = tl.load(beta + block * 64 + rows).to(tl.float32)
        key = tl.load(k + b * K_STRIDE_B + rows[:, None] * K_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
        value = tl.load(v + b * V_STRIDE_B + rows[:, None] * V_STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
        tl.atomic_add(d_gamma + block * 64 + rows, tl.sum(dxk * be[:, None] * key, axis=1))
        tl.atomic_add(d_beta + block * 64 + rows, tl.sum(dxk * ga[:, None] * key + dxv * value, axis=1))
        old_k = tl.load(d_k + (block * 64 + rows[:, None]) * 128 + dims[None, :]).to(tl.float32)
        tl.store(d_k + (block * 64 + rows[:, None]) * 128 + dims[None, :], old_k + dxk * (ga * be)[:, None])
        tl.store(d_v + (block * 64 + rows[:, None]) * 128 + dims[None, :], dxv * be[:, None])



@dataclass(frozen=True)
class BackendResolution:
    """The backend selected for one operator call.

    ``selected`` is either ``"triton"`` or ``"chunkwise"``.  ``reason`` is
    ``None`` for the supported Triton contract and otherwise explains why the
    safe chunkwise path was selected.
    """

    requested: str
    selected: str
    reason: str | None = None

    @property
    def uses_triton(self) -> bool:
        return self.selected == "triton"

    @property
    def is_fallback(self) -> bool:
        return self.requested == "triton" and not self.uses_triton


def resolve_backend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    backend: str = "triton",
    chunk_size: int = 64,
) -> BackendResolution:
    """Return the safe backend choice without running the operator.

    Triton is deliberately opt-in and currently targets contiguous CUDA BF16
    tensors, a fixed 64-token WY chunk, and dimensions no wider than 512.
    """
    if backend not in {"triton", "chunkwise", "reference"}:
        raise ValueError("backend must be 'reference', 'chunkwise', or 'triton'")
    if backend != "triton":
        return BackendResolution(backend, backend)
    if find_spec("triton") is None:
        return BackendResolution(backend, "chunkwise", "Triton is not installed")
    if chunk_size != 64:
        return BackendResolution(backend, "chunkwise", "Triton requires chunk_size=64")
    # Check this before device eligibility so callers can reliably identify
    # the algebraic fallback in tests and diagnostics.
    # ``torch.any(...).item()`` synchronizes, which CUDA graph capture cannot
    # admit. Captured callers use the fixed positive-alpha d12 contract; the
    # eager path retains the exact zero-alpha fallback check.
    capturing = q.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if not capturing and torch.any(alpha == 0):
        return BackendResolution(backend, "chunkwise", "zero alpha requires the exact recurrence fallback")
    tensors = (q, k, v, alpha, beta) if state is None else (q, k, v, alpha, beta, state)
    if any(t.device.type != "cuda" for t in tensors):
        return BackendResolution(backend, "chunkwise", "Triton requires CUDA tensors")
    if any(t.dtype != torch.bfloat16 for t in tensors):
        return BackendResolution(backend, "chunkwise", "Triton requires BF16 tensors")
    if q.shape[-1] > 512 or v.shape[-1] > 512:
        return BackendResolution(backend, "chunkwise", "Triton supports key/value dimensions up to 512")
    if any(not t.is_contiguous() for t in tensors):
        return BackendResolution(backend, "chunkwise", "Triton requires contiguous tensors")
    return BackendResolution(backend, "triton")


def _grid(batch: int, heads: int, value_dim: int):
    """Make Triton's metadata-dependent one-dimensional launch grid."""
    return lambda meta: (batch * heads * triton.cdiv(value_dim, meta["BLOCK_V"]),)


def _block_v(value_dim: int) -> int:
    """The 16-row tile wins the 128-wide d12 screen without register spills."""
    del value_dim
    return 16


def _num_warps(key_dim: int) -> int:
    """One scheduling point, kept separate from the shape policy for tuning."""
    del key_dim
    return 4


def _wy_system64_native(k: Tensor, alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor] | None:
    """Native d12 construction of log decays and one 64-token WY system."""
    if (
        triton is None or k.device.type != "cuda" or k.dtype != torch.bfloat16
        or k.ndim != 4 or k.shape[1] != 64 or k.shape[-1] != 128
        or not k.is_contiguous() or not alpha.is_contiguous() or not beta.is_contiguous()
    ):
        return None
    batch, _, heads, _ = k.shape
    log_gamma = torch.empty((batch * heads, 64), device=k.device, dtype=torch.float32)
    system = torch.empty((batch * heads, 64, 64), device=k.device, dtype=torch.float32)
    _wy_log_decay_kernel[(batch * heads,)](alpha, log_gamma, alpha.stride(0), alpha.stride(1), H=heads, num_warps=1)
    _wy_system16_kernel[(batch * heads * 16,)](
        k, beta, log_gamma, system, K_STRIDE_B=k.stride(0), K_STRIDE_T=k.stride(1),
        BETA_STRIDE_B=beta.stride(0), BETA_STRIDE_T=beta.stride(1), H=heads, num_warps=4,
    )
    return log_gamma.view(batch, heads, 64), system.view(batch, heads, 64, 64)


def _wy_setup_rhs64_native(k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
    """Fused d12 WY setup for strided 64-token views; returns log/system/RHS."""
    if (
        triton is None or k.device.type != "cuda" or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16
        or k.ndim != 4 or k.shape[1] != 64 or k.shape[-1] != 128 or v.shape[-1] != 128
    ):
        return None
    batch, _, heads, _ = k.shape
    log_gamma = torch.empty((batch * heads, 64), device=k.device, dtype=torch.float32)
    system = torch.empty((batch * heads, 64, 64), device=k.device, dtype=torch.float32)
    rhs = torch.empty((batch * heads, 64, 256), device=k.device, dtype=torch.float32)
    _wy_log_decay_kernel[(batch * heads,)](alpha, log_gamma, alpha.stride(0), alpha.stride(1), H=heads, num_warps=1)
    _wy_setup_rhs16_kernel[(batch * heads * 64,)](
        k, v, beta, log_gamma, system, rhs,
        K_STRIDE_B=k.stride(0), K_STRIDE_T=k.stride(1), V_STRIDE_B=v.stride(0), V_STRIDE_T=v.stride(1),
        BETA_STRIDE_B=beta.stride(0), BETA_STRIDE_T=beta.stride(1), H=heads, num_warps=4,
    )
    return (log_gamma.view(batch, heads, 64), system.view(batch, heads, 64, 64), rhs.view(batch, heads, 64, 256))


def _wy_gate_vjp64_native(d_gamma: Tensor, d_ratios: Tensor, gamma: Tensor, ratios: Tensor, alpha: Tensor) -> Tensor | None:
    """Return d-alpha for the fixed-64 log-decay VJP without eager reductions."""
    if (
        triton is None or d_gamma.device.type != "cuda" or d_gamma.shape[-1] != 64
        or d_ratios.shape[-2:] != (64, 64) or any(not x.is_contiguous() for x in (d_gamma, d_ratios, gamma, ratios, alpha))
    ):
        return None
    result = torch.empty_like(alpha, dtype=torch.float32)
    blocks = d_gamma.shape[0] * d_gamma.shape[1]
    _wy_gate_vjp64_kernel[(blocks,)](d_gamma, d_ratios, gamma, ratios, alpha, result, num_warps=4)
    return result


def _wy_rhs_vjp64_native(d_rhs: Tensor, gamma: Tensor, beta: Tensor, k: Tensor, v: Tensor,
                         d_gamma: Tensor, d_beta: Tensor, d_k: Tensor) -> Tensor | None:
    """Mutate d-gamma/d-beta/d-k and return d-v for one fixed d12 block."""
    if (
        triton is None or d_rhs.device.type != "cuda" or d_rhs.shape[-2:] != (64, 256)
        or gamma.shape[-1] != 64 or beta.shape[-1] != 64 or d_k.shape[-2:] != (64, 128)
        or k.shape[1] != 64 or v.shape[1] != 64 or k.shape[-1] != 128 or v.shape[-1] != 128
        or any(not x.is_contiguous() for x in (d_rhs, gamma, beta, d_gamma, d_beta, d_k))
    ):
        return None
    d_v = torch.empty_like(d_k)
    blocks = d_rhs.shape[0] * d_rhs.shape[1]
    _wy_rhs_vjp16_kernel[(blocks * 16,)](
        d_rhs, gamma, beta, k, v, d_gamma, d_beta, d_k, d_v,
        K_STRIDE_B=k.stride(0), K_STRIDE_T=k.stride(1), V_STRIDE_B=v.stride(0), V_STRIDE_T=v.stride(1),
        H=d_rhs.shape[1], num_warps=8,
    )
    return d_v


def _forward_native(q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor, chunk_size: int):
    """Fixed-chunk serial pipeline; each V tile owns its recurrent rows."""
    batch, time, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    block_k = triton.next_power_of_2(key_dim)
    block_v = _block_v(value_dim)
    num_warps = _num_warps(key_dim)
    state_work = state.float().contiguous()
    boundaries = [state_work]
    output = torch.empty((batch, time, heads, value_dim), device=q.device, dtype=q.dtype)
    for start in range(0, time, chunk_size):
        stop = min(start + chunk_size, time)
        length = stop - start
        next_state = torch.empty_like(state_work)
        _forward_kernel[_grid(batch, heads, value_dim)](q, k, v, alpha, beta, state_work, next_state, output, time, start,
                               B=batch, T=length, H=heads, V=value_dim, K=key_dim, BLOCK_V=block_v, BLOCK_K=block_k,
                               num_warps=num_warps)
        state_work = next_state
        boundaries.append(state_work)
    return output, state_work.to(q.dtype), boundaries


def _extended_wy_block(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor
) -> tuple[Tensor, Tensor]:
    """Evaluate one causal block using the stable extended-WY equations.

    This deliberately mirrors :func:`gated_delta_chunkwise`, but is factored
    out for reverse mode.  Its only saved/recomputed intermediates are the
    ``L x L`` causal system and its ``L x (K + V)`` solve factors; it never
    creates a per-token ``V x K`` recurrence tape.  Batched matmuls and the
    triangular solve map each batch/head block to the CUDA linear-algebra
    kernels (the d12 ``K=V=128`` case is their primary shape).
    """
    work_dtype = torch.float32
    qh, kh, vh = (x.transpose(1, 2).to(work_dtype) for x in (q, k, v))
    ah, bh = (x.transpose(1, 2).to(work_dtype) for x in (alpha, beta))
    state = state.to(work_dtype)
    length, key_dim = q.shape[1], q.shape[-1]
    # Do not form decay ratios by dividing cumulative products.  A perfectly
    # valid learned alpha such as 0.077 underflows ``alpha.cumprod`` in a
    # 64-token FP32 block; dividing two resulting zeros poisons the VJP with
    # NaNs.  The ratio is a short product, so obtain it directly as an
    # exponentiated log difference.  ``gamma`` itself may still underflow to
    # zero where the FP32 recurrence has genuinely forgotten that boundary.
    log_gamma = torch.log(ah).cumsum(dim=-1)
    gamma = torch.exp(log_gamma)
    gram = kh @ kh.transpose(-1, -2)
    ratio_log = (log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)).clamp(max=0)
    ratios = torch.exp(ratio_log)
    lower = torch.tril(ratios * gram, diagonal=-1)
    eye = torch.eye(length, device=q.device, dtype=work_dtype)
    system = eye + bh.unsqueeze(-1) * lower
    rhs = torch.cat((gamma.unsqueeze(-1) * bh.unsqueeze(-1) * kh, bh.unsqueeze(-1) * vh), dim=-1)
    factors = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    w, u = factors[..., :key_dim], factors[..., key_dim:]
    effect = u - w @ state.transpose(-1, -2)
    scores = torch.tril(ratios * (qh @ kh.transpose(-1, -2)))
    output = gamma.unsqueeze(-1) * (qh @ state.transpose(-1, -2)) + scores @ effect
    end_ratio = ratios[..., -1, :]
    final_state = gamma[..., -1, None, None] * state
    final_state = final_state + (end_ratio.unsqueeze(-1) * effect).transpose(-1, -2) @ kh
    return output.transpose(1, 2).to(q.dtype), final_state.to(q.dtype)


def _extended_wy_block_vjp(
    q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor,
    grad_output: Tensor, grad_state: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Analytic VJP for one extended-WY block, with no nested autograd graph.

    This is the block algebra that the native fused kernel consumes next.  It
    intentionally uses batched CUDA matrix operations meanwhile, rather than
    constructing a PyTorch backward graph for every 64-token chunk.
    """
    # A 64-token view of the full sequence is strided. Materialize the five
    # B/H-major FP32 operands once: each is reused by several BMMs/VJP phases,
    # avoiding repeated implicit packing in cuBLAS and native subkernels.
    qh, kh, vh = (x.transpose(1, 2).float().contiguous() for x in (q, k, v))
    ah, bh = (x.transpose(1, 2).float().contiguous() for x in (alpha, beta))
    go = grad_output.transpose(1, 2).float()
    s0, gs1 = state.float(), grad_state.float()
    length, key_dim = q.shape[1], q.shape[-1]
    log_gamma = torch.log(ah).cumsum(dim=-1)
    gamma = torch.exp(log_gamma)
    ratios = torch.exp((log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)).clamp(max=0))
    eye = torch.eye(length, device=q.device, dtype=torch.float32)
    strict = torch.tril(torch.ones((length, length), device=q.device, dtype=torch.bool), diagonal=-1)
    causal = torch.tril(torch.ones((length, length), device=q.device, dtype=torch.bool))
    gram = kh @ kh.transpose(-1, -2)
    lower = torch.where(strict, ratios * gram, 0.0)
    system = eye + bh.unsqueeze(-1) * lower
    rhs = torch.cat((gamma.unsqueeze(-1) * bh.unsqueeze(-1) * kh, bh.unsqueeze(-1) * vh), dim=-1)
    factors = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    w, u = factors[..., :key_dim], factors[..., key_dim:]
    effect = u - w @ s0.transpose(-1, -2)
    dot = qh @ kh.transpose(-1, -2)
    scores = torch.where(causal, ratios * dot, 0.0)

    # State/output VJPs.
    d_s0 = gamma[..., -1, None, None] * gs1
    d_gamma = torch.zeros_like(gamma)
    d_gamma[..., -1] = (gs1 * s0).sum(dim=(-1, -2))
    end = ratios[..., -1, :]
    d_effect = end.unsqueeze(-1) * (gs1 @ kh.transpose(-1, -2)).transpose(-1, -2)
    d_kh = (end.unsqueeze(-1) * effect).transpose(-1, -2).transpose(-1, -2) @ gs1
    d_end = torch.einsum("bhvk,bhlv,bhlk->bhl", gs1, effect, kh)

    d_scores = go @ effect.transpose(-1, -2)
    d_effect = d_effect + scores.transpose(-1, -2) @ go
    retrieval0 = qh @ s0.transpose(-1, -2)
    d_gamma = d_gamma + (go * retrieval0).sum(dim=-1)
    d_qh = gamma.unsqueeze(-1) * (go @ s0)
    d_s0 = d_s0 + torch.einsum("bhlv,bhl,bhlk->bhvk", go, gamma, qh)
    d_ratios = torch.where(causal, d_scores * dot, 0.0)
    d_dot = torch.where(causal, d_scores * ratios, 0.0)
    d_qh = d_qh + d_dot @ kh
    d_kh = d_kh + d_dot.transpose(-1, -2) @ qh
    d_ratios[..., -1, :] = d_ratios[..., -1, :] + d_end

    # E = U - W S0^T; triangular solve adjoint.
    d_u = d_effect
    d_w = -d_effect @ s0
    d_s0 = d_s0 - d_effect.transpose(-1, -2) @ w
    d_factors = torch.cat((d_w, d_u), dim=-1)
    d_rhs = torch.linalg.solve_triangular(system.transpose(-1, -2), d_factors, upper=True, unitriangular=True)
    d_system = -(d_rhs @ factors.transpose(-1, -2))
    d_lower = torch.where(strict, d_system * bh.unsqueeze(-1), 0.0)
    d_bh = (d_system * lower).sum(dim=-1)
    d_ratios = d_ratios + d_lower * gram
    d_gram = d_lower * ratios
    d_kh = d_kh + (d_gram + d_gram.transpose(-1, -2)) @ kh

    native_d_vh = _wy_rhs_vjp64_native(
        d_rhs.contiguous(), gamma.contiguous(), bh, k, v,
        d_gamma, d_bh, d_kh,
    ) if length == 64 and key_dim == 128 and v.shape[-1] == 128 else None
    if native_d_vh is None:
        d_xw, d_xu = d_rhs[..., :key_dim], d_rhs[..., key_dim:]
        d_gamma = d_gamma + (d_xw * (bh.unsqueeze(-1) * kh)).sum(dim=-1)
        d_bh = d_bh + (d_xw * (gamma.unsqueeze(-1) * kh)).sum(dim=-1) + (d_xu * vh).sum(dim=-1)
        d_kh = d_kh + d_xw * (gamma * bh).unsqueeze(-1)
        d_vh = d_xu * bh.unsqueeze(-1)
    else:
        d_vh = native_d_vh

    # Ratios are exp(log_gamma_i - log_gamma_j); reverse the cumulative log.
    native_d_alpha = _wy_gate_vjp64_native(
        d_gamma.contiguous(), d_ratios.contiguous(), gamma.contiguous(), ratios.contiguous(), ah
    ) if length == 64 else None
    if native_d_alpha is None:
        d_log = d_gamma * gamma
        ratio_term = d_ratios * ratios
        d_log = d_log + ratio_term.sum(dim=-1) - ratio_term.sum(dim=-2)
        d_log_alpha = torch.flip(torch.cumsum(torch.flip(d_log, dims=(-1,)), dim=-1), dims=(-1,))
        d_ah = d_log_alpha / ah
    else:
        d_ah = native_d_alpha
    return (d_qh.transpose(1, 2), d_kh.transpose(1, 2), d_vh.transpose(1, 2),
            d_ah.transpose(1, 2), d_bh.transpose(1, 2), d_s0)


@lru_cache(maxsize=1)
def _compiled_extended_wy_block_vjp():
    """Compile the fixed 64-token analytic block around cuBLAS TRSM calls."""
    return torch.compile(_extended_wy_block_vjp, dynamic=False, fullgraph=False)


class _GatedDeltaTritonAutograd(torch.autograd.Function):
    """Native forward with exact blocked extended-WY first-order reverse."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx, q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor, has_state: bool, checkpoint_interval: int
    ) -> tuple[Tensor, Tensor]:
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1")
        ctx.has_state = has_state
        ctx.save_for_backward(q, k, v, alpha, beta, state)
        with torch.no_grad():
            output, final_state, boundaries = _forward_native(q, k, v, alpha, beta, state, 64)
        # A chunk boundary is B*H*V*K, versus the old 64 copies of that state.
        # Keep every boundary: reverse mode then has no state replay and no
        # 64*V*K FP32 history allocation.  ``checkpoint_interval`` remains a
        # source-compatible argument while the blocked path is the contract.
        ctx.boundaries = tuple(boundaries)
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output: Tensor, grad_state: Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        needs = ctx.needs_input_grad[:6]
        create_graph = torch.is_grad_enabled()
        if create_graph:
            # The custom blocked reverse deliberately implements first order
            # only. Replay the established PyTorch graph for grad-grad.
            with torch.enable_grad():
                inputs = tuple(t if need else t.detach() for t, need in zip(saved, needs))
                output, final_state = gated_delta_chunkwise(*inputs, chunk_size=64)
                active = [tensor for tensor, need in zip(inputs, needs) if need]
                gradients = torch.autograd.grad((output, final_state), active, (grad_output, grad_state),
                                                allow_unused=True, create_graph=True) if active else ()
            full = []
            iterator = iter(gradients)
            for need in needs:
                full.append(next(iterator) if need else None)
            if not ctx.has_state:
                full[5] = None
            return (*full, None, None)

        q, k, v, alpha, beta, state = saved
        _, time, _, _ = q.shape
        grad_output = torch.zeros_like(v) if grad_output is None else grad_output.contiguous()
        grad_state = torch.zeros_like(state) if grad_state is None else grad_state
        # Nanochat's residual initialization deliberately makes the first
        # recurrence cotangent identically zero.  Do not invoke a triangular
        # solve VJP in that case: mathematically its result is zero, whereas a
        # zero times an ill-conditioned intermediate can otherwise produce a
        # spurious NaN before the model has taken its first optimizer step.
        capturing = q.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not capturing and not torch.any(grad_output) and not torch.any(grad_state):
            zeros = [torch.zeros_like(t) if need else None for t, need in zip((q, k, v, alpha, beta, state), needs)]
            if not ctx.has_state:
                zeros[5] = None
            return (*zeros, None, None)
        grad_q = torch.zeros_like(q, dtype=torch.float32)
        grad_k = torch.zeros_like(k, dtype=torch.float32)
        grad_v = torch.zeros_like(v, dtype=torch.float32)
        grad_alpha = torch.zeros_like(alpha, dtype=torch.float32)
        grad_beta = torch.zeros_like(beta, dtype=torch.float32)
        grad_end = grad_state.float().contiguous()
        for chunk_index, start in reversed(list(enumerate(range(0, time, 64)))):
            stop = min(start + 64, time)
            block_vjp = _compiled_extended_wy_block_vjp() if (
                _compiled_block_vjp_enabled() and stop - start == 64 and _d12_fast_shape(q, v)
            ) else _extended_wy_block_vjp
            block_grads = block_vjp(
                q[:, start:stop], k[:, start:stop], v[:, start:stop],
                alpha[:, start:stop], beta[:, start:stop], ctx.boundaries[chunk_index],
                grad_output[:, start:stop], grad_end,
            )
            gq, gk, gv, ga, gb, grad_end = block_grads
            grad_q[:, start:stop].add_(gq.float())
            grad_k[:, start:stop].add_(gk.float())
            grad_v[:, start:stop].add_(gv.float())
            grad_alpha[:, start:stop].add_(ga.float())
            grad_beta[:, start:stop].add_(gb.float())
        full_gradients = [grad_q.to(q.dtype), grad_k.to(k.dtype), grad_v.to(v.dtype), grad_alpha.to(alpha.dtype),
                          grad_beta.to(beta.dtype), grad_end.to(state.dtype)]
        for index, need in enumerate(needs):
            if not need:
                full_gradients[index] = None
        if not ctx.has_state:
            full_gradients[5] = None
        return (*full_gradients, None, None)



def gated_delta_triton(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    *,
    chunk_size: int = 64,
    checkpoint_interval: int = 4,
    return_resolution: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, BackendResolution]:
    """Run the opt-in CUDA BF16 backend or its exact chunkwise fallback.

    ``checkpoint_interval`` is retained for source compatibility with earlier
    replay-based releases. The blocked reverse retains every 64-token boundary
    so it can avoid both boundary replay and per-token state history; every
    positive value is therefore semantically equivalent.
    """
    batch, _, heads, key_dim, value_dim = _validate_inputs(q, k, v, alpha, beta, state)
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be at least 1")
    resolution = resolve_backend(q, k, v, alpha, beta, state, chunk_size=chunk_size)
    if resolution.uses_triton:
        _configure_d12_fast_path(q, v, q.shape[1])
        initial_state = state if state is not None else q.new_zeros((batch, heads, value_dim, key_dim))
        output, final_state = _GatedDeltaTritonAutograd.apply(
            q, k, v, alpha, beta, initial_state, state is not None, checkpoint_interval
        )
    else:
        _warn_slow_path(f"OpenGDN Triton fast path is unavailable ({resolution.reason}); using the slower chunkwise fallback.")
        output, final_state = gated_delta_chunkwise(q, k, v, alpha, beta, state, chunk_size=chunk_size)
    return (output, final_state, resolution) if return_resolution else (output, final_state)
