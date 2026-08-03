"""Opt-in CUDA entry point for the Gated Delta Triton backend.

The implementation has three deliberately small kernel phases:

* **forward** assigns each program a tile of V rows and advances it through a
  64-token causal chunk;
* **replay** regenerates the pre-token states needed by reverse mode from a
  saved chunk boundary;
* **backward** walks that scratch in reverse, atomically reducing Q/K/gate
  gradients across V tiles.

All state arithmetic and gradient accumulation is FP32; public tensors remain
BF16. Unsupported inputs take the existing chunkwise PyTorch path, and
higher-order derivatives deliberately replay that path rather than pretending
the first-order atomic kernels are differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec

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


if triton is not None:

    @triton.jit
    # One program owns a small block of value rows for one (batch, head).
    # The rows are independent conditioned on K, so this is race-free while
    # retaining the token order inside the fixed-size chunk.
    def _forward_kernel(q, k, v, alpha, beta, state_in, state_out, output, B: tl.constexpr, T: tl.constexpr,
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
            sequence_base = (b * T + t) * H + h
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
    # Reverse each chunk in one program.  q/k and scalar-gate gradients are
    # reductions across V tiles, hence their FP32 atomic accumulation below.
    def _backward_kernel(q, k, v, alpha, beta, state_before, grad_output, grad_state_end, grad_state_start,
                         grad_q, grad_k, grad_v, grad_alpha, grad_beta, B: tl.constexpr, T: tl.constexpr,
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
        g = tl.load(grad_state_end + state_base, mask=valid, other=0.0).to(tl.float32)
        for reverse_t in range(0, T):
            t = T - 1 - reverse_t
            sequence_base = (b * T + t) * H + h
            history_base = (((b * H + h) * T + t) * V + rows[:, None]) * K + cols[None, :]
            previous = tl.load(state_before + history_base, mask=valid, other=0.0).to(tl.float32)
            key = tl.load(k + sequence_base * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            query = tl.load(q + sequence_base * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            value = tl.load(v + sequence_base * V + rows, mask=rows < V, other=0.0).to(tl.float32)
            a = tl.load(alpha + sequence_base).to(tl.float32)
            be = tl.load(beta + sequence_base).to(tl.float32)
            go = tl.load(grad_output + sequence_base * V + rows, mask=rows < V, other=0.0).to(tl.float32)
            retrieved = tl.sum(previous * key[None, :], axis=1)
            current = a * (previous - be * retrieved[:, None] * key[None, :]) + be * value[:, None] * key[None, :]
            # Output contribution: o = S_new q, so dS_new += do q^T.
            g = g + go[:, None] * query[None, :]
            gk_rows = tl.sum(g * key[None, :], axis=1)
            grad_key = -a * be * (tl.sum(g * retrieved[:, None], axis=0) + tl.sum(previous * gk_rows[:, None], axis=0))
            grad_key += be * tl.sum(g * value[:, None], axis=0)
            grad_query = tl.sum(current * go[:, None], axis=0)
            # Reduce both the value-row and key dimensions for scalar gates.
            grad_a = tl.sum(tl.sum(g * (previous - be * retrieved[:, None] * key[None, :]), axis=1), axis=0)
            grad_b = tl.sum(gk_rows * (value - a * retrieved), axis=0)
            tl.atomic_add(grad_k + sequence_base * K + cols, grad_key, mask=cols < K)
            tl.atomic_add(grad_q + sequence_base * K + cols, grad_query, mask=cols < K)
            tl.atomic_add(grad_alpha + sequence_base, grad_a)
            tl.atomic_add(grad_beta + sequence_base, grad_b)
            tl.store(grad_v + sequence_base * V + rows, be * gk_rows, mask=rows < V)
            # Propagate through S_new = a(S - b(Sk)k^T) + bvk^T.
            g = a * (g - be * gk_rows[:, None] * key[None, :])
        tl.store(grad_state_start + state_base, g, mask=valid)


    @triton.jit
    # Backward needs S before every token.  Replay a chunk once into compact
    # FP32 scratch, then consume it in reverse; no forward autograd graph is
    # retained.
    def _replay_kernel(k, v, alpha, beta, state_in, state_history, B: tl.constexpr, T: tl.constexpr,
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
            history_base = (((b * H + h) * T + t) * V + rows[:, None]) * K + cols[None, :]
            tl.store(state_history + history_base, s, mask=valid)
            sequence_base = (b * T + t) * H + h
            key = tl.load(k + sequence_base * K + cols, mask=cols < K, other=0.0).to(tl.float32)
            value = tl.load(v + sequence_base * V + rows, mask=rows < V, other=0.0).to(tl.float32)
            a = tl.load(alpha + sequence_base).to(tl.float32)
            be = tl.load(beta + sequence_base).to(tl.float32)
            retrieved = tl.sum(s * key[None, :], axis=1)
            s = a * (s - be * retrieved[:, None] * key[None, :]) + be * value[:, None] * key[None, :]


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
    if torch.any(alpha == 0):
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


def _forward_native(q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor, chunk_size: int):
    """Fixed-chunk serial pipeline; each V tile owns its recurrent rows."""
    batch, time, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    block_k = triton.next_power_of_2(key_dim)
    block_v = _block_v(value_dim)
    num_warps = _num_warps(key_dim)
    state_work = state.float().contiguous()
    boundaries = [state_work]
    outputs = []
    for start in range(0, time, chunk_size):
        stop = min(start + chunk_size, time)
        length = stop - start
        q_chunk, k_chunk, v_chunk = (x[:, start:stop].contiguous() for x in (q, k, v))
        a_chunk, b_chunk = alpha[:, start:stop].contiguous(), beta[:, start:stop].contiguous()
        output = torch.empty((batch, length, heads, value_dim), device=q.device, dtype=q.dtype)
        next_state = torch.empty_like(state_work)
        _forward_kernel[_grid(batch, heads, value_dim)](q_chunk, k_chunk, v_chunk, a_chunk, b_chunk, state_work, next_state, output,
                               B=batch, T=length, H=heads, V=value_dim, K=key_dim, BLOCK_V=block_v, BLOCK_K=block_k,
                               num_warps=num_warps)
        outputs.append(output)
        state_work = next_state
        boundaries.append(state_work)
    return torch.cat(outputs, dim=1), state_work.to(q.dtype), boundaries


def _replay_boundary(q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, checkpoints, target_chunk: int):
    """Rebuild the state before ``target_chunk`` from its nearest checkpoint."""
    checkpoint_chunk = max(index for index in checkpoints if index <= target_chunk)
    state = checkpoints[checkpoint_chunk]
    for index in range(checkpoint_chunk, target_chunk):
        start, stop = index * 64, min((index + 1) * 64, q.shape[1])
        _, state, _ = _forward_native(q[:, start:stop], k[:, start:stop], v[:, start:stop],
                                      alpha[:, start:stop], beta[:, start:stop], state, 64)
        state = state.float().contiguous()
    return state


class _GatedDeltaTritonAutograd(torch.autograd.Function):
    """Native first-order kernels with a chunkwise grad-grad fallback."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx, q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor, state: Tensor, has_state: bool, checkpoint_interval: int
    ) -> tuple[Tensor, Tensor]:
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1")
        ctx.has_state = has_state
        ctx.checkpoint_interval = checkpoint_interval
        ctx.save_for_backward(q, k, v, alpha, beta, state)
        with torch.no_grad():
            output, final_state, boundaries = _forward_native(q, k, v, alpha, beta, state, 64)
        # Save only segment boundaries.  The reverse pass replays at most
        # checkpoint_interval - 1 chunks to recover a missing boundary.
        ctx.checkpoints = {index: boundary for index, boundary in enumerate(boundaries)
                           if index % checkpoint_interval == 0 or index == len(boundaries) - 1}
        return output, final_state

    @staticmethod
    def backward(ctx, grad_output: Tensor, grad_state: Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        needs = ctx.needs_input_grad[:6]
        create_graph = torch.is_grad_enabled()
        if create_graph:
            # Native atomics deliberately implement first order only.  Replay
            # the established PyTorch graph when the caller asks for grad-grad.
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
        batch, time, heads, key_dim = q.shape
        value_dim = v.shape[-1]
        block_k = triton.next_power_of_2(key_dim)
        block_v = _block_v(value_dim)
        num_warps = _num_warps(key_dim)
        grad_output = torch.zeros_like(v) if grad_output is None else grad_output.contiguous()
        grad_state = torch.zeros_like(state) if grad_state is None else grad_state
        grad_q = torch.zeros_like(q, dtype=torch.float32)
        grad_k = torch.zeros_like(k, dtype=torch.float32)
        grad_v = torch.empty_like(v, dtype=torch.float32)
        grad_alpha = torch.zeros_like(alpha, dtype=torch.float32)
        grad_beta = torch.zeros_like(beta, dtype=torch.float32)
        grad_end = grad_state.float().contiguous()
        for chunk_index, start in reversed(list(enumerate(range(0, time, 64)))):
            stop = min(start + 64, time)
            length = stop - start
            q_chunk, k_chunk, v_chunk = (x[:, start:stop].contiguous() for x in (q, k, v))
            a_chunk, b_chunk = alpha[:, start:stop].contiguous(), beta[:, start:stop].contiguous()
            history = torch.empty((batch, heads, length, value_dim, key_dim), device=q.device, dtype=torch.float32)
            boundary = _replay_boundary(q, k, v, alpha, beta, ctx.checkpoints, chunk_index)
            _replay_kernel[_grid(batch, heads, value_dim)](k_chunk, v_chunk, a_chunk, b_chunk, boundary, history,
                                  B=batch, T=length, H=heads, V=value_dim, K=key_dim, BLOCK_V=block_v, BLOCK_K=block_k,
                                  num_warps=num_warps)
            grad_start = torch.empty_like(grad_end)
            _backward_kernel[_grid(batch, heads, value_dim)](q_chunk, k_chunk, v_chunk, a_chunk, b_chunk, history, grad_output[:, start:stop].contiguous(),
                                    grad_end, grad_start, grad_q[:, start:stop], grad_k[:, start:stop], grad_v[:, start:stop],
                                    grad_alpha[:, start:stop], grad_beta[:, start:stop], B=batch, T=length, H=heads,
                                    V=value_dim, K=key_dim, BLOCK_V=block_v, BLOCK_K=block_k, num_warps=num_warps)
            grad_end = grad_start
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

    ``checkpoint_interval`` controls the public checkpointing policy.  The
    current replay implementation checkpoints the operator boundary itself;
    it is semantically equivalent for every positive interval and intentionally
    keeps the argument stable for the native segmented backward implementation.
    """
    batch, _, heads, key_dim, value_dim = _validate_inputs(q, k, v, alpha, beta, state)
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be at least 1")
    resolution = resolve_backend(q, k, v, alpha, beta, state, chunk_size=chunk_size)
    if resolution.uses_triton:
        initial_state = state if state is not None else q.new_zeros((batch, heads, value_dim, key_dim))
        output, final_state = _GatedDeltaTritonAutograd.apply(
            q, k, v, alpha, beta, initial_state, state is not None, checkpoint_interval
        )
    else:
        output, final_state = gated_delta_chunkwise(q, k, v, alpha, beta, state, chunk_size=chunk_size)
    return (output, final_state, resolution) if return_resolution else (output, final_state)
