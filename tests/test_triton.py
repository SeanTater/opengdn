import pytest
import torch

from opengdn import GatedDeltaMixer, gated_delta_chunkwise, gated_delta_triton, resolve_backend
from opengdn.reference import gated_delta
from opengdn.triton import (
    OpenGDNPerformanceWarning,
    _compiled_block_vjp_enabled,
    _extended_wy_block,
    _wy_gate_vjp64_native,
    _wy_setup_rhs64_native,
    _wy_system64_native,
)


def test_triton_resolution_is_explicit_on_cpu():
    q = torch.randn(1, 64, 1, 3)
    resolution = resolve_backend(q, q, torch.randn(1, 64, 1, 5), torch.ones(1, 64, 1), torch.ones(1, 64, 1))
    assert resolution.requested == "triton"
    assert resolution.selected == "chunkwise"
    assert resolution.reason == "Triton requires CUDA tensors"


def test_fast_block_vjp_defaults_on_and_slow_backend_is_noisy(monkeypatch):
    monkeypatch.delenv("OPENGDN_DISABLE_FAST_PATH", raising=False)
    monkeypatch.delenv("OPENGDN_DISABLE_COMPILED_BLOCK_VJP", raising=False)
    assert _compiled_block_vjp_enabled()
    monkeypatch.setenv("OPENGDN_DISABLE_COMPILED_BLOCK_VJP", "1")
    assert not _compiled_block_vjp_enabled()
    with pytest.warns(OpenGDNPerformanceWarning, match="slower explicit opt-out"):
        GatedDeltaMixer(d_model=8, num_heads=2, backend="reference")


def test_triton_cpu_fallback_is_chunkwise_exact_and_accepts_independent_dimensions():
    torch.manual_seed(61)
    q = torch.randn(1, 11, 2, 3, dtype=torch.float64, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(1, 11, 2, 5, dtype=torch.float64, requires_grad=True)
    alpha = torch.sigmoid(torch.randn(1, 11, 2, dtype=torch.float64)).requires_grad_()
    beta = torch.sigmoid(torch.randn(1, 11, 2, dtype=torch.float64)).requires_grad_()
    state = torch.randn(1, 2, 5, 3, dtype=torch.float64, requires_grad=True)
    expected = gated_delta_chunkwise(q, k, v, alpha, beta, state, chunk_size=64)
    actual_output, actual_state, resolution = gated_delta_triton(
        q, k, v, alpha, beta, state, return_resolution=True
    )
    assert resolution.is_fallback
    torch.testing.assert_close(actual_output, expected[0])
    torch.testing.assert_close(actual_state, expected[1])


def test_triton_zero_alpha_and_chunk_size_are_explicit_fallbacks():
    q = torch.randn(1, 64, 1, 2)
    alpha = torch.ones(1, 64, 1)
    alpha[:, 3] = 0
    zero = resolve_backend(q, q, q, alpha, torch.ones_like(alpha))
    non64 = resolve_backend(q, q, q, torch.ones_like(alpha), torch.ones_like(alpha), chunk_size=32)
    assert zero.is_fallback and "zero alpha" in zero.reason
    assert non64.is_fallback and "chunk_size=64" in non64.reason


def test_triton_mixer_cpu_fallback_matches_chunkwise_mixer():
    torch.manual_seed(62)
    triton = GatedDeltaMixer(d_model=8, num_heads=2, backend="triton").double()
    chunkwise = GatedDeltaMixer(d_model=8, num_heads=2, backend="chunkwise", chunk_size=64).double()
    chunkwise.load_state_dict(triton.state_dict())
    x = torch.randn(1, 7, 8, dtype=torch.float64)
    torch.testing.assert_close(triton(x), chunkwise(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_triton_checkpoint_intervals_are_output_and_state_equivalent():
    torch.manual_seed(64)
    q = torch.nn.functional.normalize(torch.randn(1, 71, 1, 17, device="cuda", dtype=torch.bfloat16), dim=-1)
    k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn(1, 71, 1, 31, device="cuda", dtype=torch.bfloat16)
    alpha = torch.full((1, 71, 1), 0.8, device="cuda", dtype=torch.bfloat16)
    beta = torch.full((1, 71, 1), 0.4, device="cuda", dtype=torch.bfloat16)
    interval_1 = gated_delta_triton(q, k, v, alpha, beta, checkpoint_interval=1)
    interval_4 = gated_delta_triton(q, k, v, alpha, beta, checkpoint_interval=4)
    for actual, expected in zip(interval_1, interval_4):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_triton_multi_batch_gradient_addressing_matches_chunkwise():
    """Exercise full-sequence gradient offsets for the second batch element."""
    torch.manual_seed(65)
    base = (
        torch.nn.functional.normalize(torch.randn(2, 71, 2, 17, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.nn.functional.normalize(torch.randn(2, 71, 2, 17, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.randn(2, 71, 2, 31, device="cuda", dtype=torch.bfloat16),
        torch.full((2, 71, 2), 0.8, device="cuda", dtype=torch.bfloat16),
        torch.full((2, 71, 2), 0.4, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 2, 31, 17, device="cuda", dtype=torch.bfloat16),
    )

    def gradients(function):
        inputs = tuple(item.detach().requires_grad_() for item in base)
        output, final_state = function(*inputs)
        return torch.autograd.grad(output.float().square().mean() + final_state.float().square().mean(), inputs)

    actual = gradients(gated_delta_triton)
    expected = gradients(lambda *args: gated_delta_chunkwise(*args, chunk_size=64))
    for actual_gradient, expected_gradient in zip(actual, expected):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("key_dim,value_dim,time", [(1, 5, 64), (17, 31, 71), (128, 128, 128), (512, 7, 65)])
def test_triton_supported_cuda_bf16_matches_chunkwise_outputs_and_gradients(key_dim, value_dim, time):
    torch.manual_seed(63 + key_dim)
    inputs = [
        torch.nn.functional.normalize(torch.randn(1, time, 1, key_dim, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.nn.functional.normalize(torch.randn(1, time, 1, key_dim, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.randn(1, time, 1, value_dim, device="cuda", dtype=torch.bfloat16),
        torch.sigmoid(torch.randn(1, time, 1, device="cuda", dtype=torch.float32) + 2).to(torch.bfloat16),
        torch.sigmoid(torch.randn(1, time, 1, device="cuda", dtype=torch.float32)).to(torch.bfloat16),
        torch.randn(1, 1, value_dim, key_dim, device="cuda", dtype=torch.bfloat16),
    ]

    def run(function):
        values = [item.detach().requires_grad_() for item in inputs]
        output, final_state = function(*values)
        gradients = torch.autograd.grad(output.float().square().mean() + final_state.float().square().mean(), values)
        return output, final_state, gradients

    actual_output, actual_state, actual_gradients = run(gated_delta_triton)
    expected_output, expected_state, expected_gradients = run(lambda *args: gated_delta_chunkwise(*args, chunk_size=64))
    torch.testing.assert_close(actual_output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(actual_state, expected_state, rtol=3e-2, atol=3e-2)
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("time", [64, 71, 2048])
def test_triton_blocked_backward_d12_parity_with_nonzero_initial_state(time):
    """The no-history reverse path must cover full blocks, tails, and streams."""
    torch.manual_seed(700 + time)
    base = [
        torch.nn.functional.normalize(torch.randn(1, time, 1, 128, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.nn.functional.normalize(torch.randn(1, time, 1, 128, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.randn(1, time, 1, 128, device="cuda", dtype=torch.bfloat16),
        torch.full((1, time, 1), 0.85, device="cuda", dtype=torch.bfloat16),
        torch.full((1, time, 1), 0.35, device="cuda", dtype=torch.bfloat16),
        torch.randn(1, 1, 128, 128, device="cuda", dtype=torch.bfloat16),
    ]

    def run(function):
        values = [value.detach().requires_grad_() for value in base]
        output, final_state = function(*values)
        gradients = torch.autograd.grad(output.float().square().mean() + final_state.float().square().mean(), values)
        return output, final_state, gradients

    actual_output, actual_state, actual_gradients = run(gated_delta_triton)
    expected_output, expected_state, expected_gradients = run(lambda *args: gated_delta_chunkwise(*args, chunk_size=64))
    torch.testing.assert_close(actual_output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(actual_state, expected_state, rtol=3e-2, atol=3e-2)
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_extended_wy_vjp_handles_fp32_decay_underflow_without_zero_over_zero():
    """Small positive alpha is valid even when a 64-token product is zero."""
    torch.manual_seed(811)
    time, width = 64, 8
    base = [
        torch.nn.functional.normalize(torch.randn(1, time, 1, width, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.nn.functional.normalize(torch.randn(1, time, 1, width, device="cuda", dtype=torch.bfloat16), dim=-1),
        torch.randn(1, time, 1, width, device="cuda", dtype=torch.bfloat16),
        torch.full((1, time, 1), 0.077, device="cuda", dtype=torch.bfloat16),
        torch.full((1, time, 1), 0.4, device="cuda", dtype=torch.bfloat16),
        torch.randn(1, 1, width, width, device="cuda", dtype=torch.bfloat16),
    ]

    def run(function):
        values = [value.detach().requires_grad_() for value in base]
        output, final_state = function(*values)
        gradients = torch.autograd.grad(output.float().square().mean() + final_state.float().square().mean(), values)
        return output, final_state, gradients

    actual_output, actual_state, actual_gradients = run(_extended_wy_block)
    expected_output, expected_state, expected_gradients = run(gated_delta)
    assert all(torch.isfinite(gradient).all() for gradient in actual_gradients)
    torch.testing.assert_close(actual_output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(actual_state, expected_state, rtol=3e-2, atol=3e-2)
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_triton_d12_system_setup_matches_fp32_wy_algebra():
    """Keep tensor-specific stride addressing covered for the future fused path."""
    torch.manual_seed(912)
    k = torch.nn.functional.normalize(
        torch.randn(2, 64, 3, 128, device="cuda", dtype=torch.bfloat16), dim=-1
    ).contiguous()
    alpha = torch.sigmoid(torch.randn(2, 64, 3, device="cuda")).to(torch.bfloat16).contiguous()
    beta = torch.sigmoid(torch.randn(2, 64, 3, device="cuda")).to(torch.bfloat16).contiguous()
    result = _wy_system64_native(k, alpha, beta)
    assert result is not None
    log_gamma, actual = result
    ah, bh, kh = alpha.transpose(1, 2).float(), beta.transpose(1, 2).float(), k.transpose(1, 2).float()
    expected_log_gamma = torch.log(ah).cumsum(dim=-1)
    ratios = torch.exp((expected_log_gamma.unsqueeze(-1) - expected_log_gamma.unsqueeze(-2)).clamp(max=0))
    expected = torch.eye(64, device="cuda") + bh.unsqueeze(-1) * torch.tril(
        ratios * (kh @ kh.transpose(-1, -2)), diagonal=-1
    )
    torch.testing.assert_close(log_gamma, expected_log_gamma, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_triton_d12_fused_setup_rhs_handles_strided_chunk_views():
    torch.manual_seed(913)
    k = torch.nn.functional.normalize(torch.randn(2, 128, 3, 128, device="cuda", dtype=torch.bfloat16), dim=-1)
    v = torch.randn_like(k)
    alpha = torch.sigmoid(torch.randn(2, 128, 3, device="cuda")).to(torch.bfloat16)
    beta = torch.sigmoid(torch.randn(2, 128, 3, device="cuda")).to(torch.bfloat16)
    k, v, alpha, beta = (tensor[:, 64:128] for tensor in (k, v, alpha, beta))
    result = _wy_setup_rhs64_native(k, v, alpha, beta)
    assert result is not None
    log_gamma, system, rhs = result
    ah, bh = alpha.transpose(1, 2).float(), beta.transpose(1, 2).float()
    kh, vh = k.transpose(1, 2).float(), v.transpose(1, 2).float()
    expected_log_gamma = torch.log(ah).cumsum(dim=-1)
    ratios = torch.exp((expected_log_gamma.unsqueeze(-1) - expected_log_gamma.unsqueeze(-2)).clamp(max=0))
    expected_system = torch.eye(64, device="cuda") + bh.unsqueeze(-1) * torch.tril(
        ratios * (kh @ kh.transpose(-1, -2)), diagonal=-1
    )
    expected_rhs = torch.cat(
        (torch.exp(expected_log_gamma).unsqueeze(-1) * bh.unsqueeze(-1) * kh, bh.unsqueeze(-1) * vh), dim=-1
    )
    torch.testing.assert_close(log_gamma, expected_log_gamma, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(system, expected_system, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(rhs, expected_rhs, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_triton_gate_vjp_matches_log_decay_adjoint():
    torch.manual_seed(914)
    shape = (2, 3, 64)
    alpha = torch.sigmoid(torch.randn(shape, device="cuda", dtype=torch.float32)).contiguous()
    gamma = torch.exp(torch.log(alpha).cumsum(dim=-1)).contiguous()
    ratios = torch.exp((torch.log(alpha).cumsum(-1).unsqueeze(-1) - torch.log(alpha).cumsum(-1).unsqueeze(-2)).clamp(max=0)).contiguous()
    d_gamma = torch.randn(shape, device="cuda", dtype=torch.float32).contiguous()
    d_ratios = torch.randn(2, 3, 64, 64, device="cuda", dtype=torch.float32).contiguous()
    actual = _wy_gate_vjp64_native(d_gamma, d_ratios, gamma, ratios, alpha)
    assert actual is not None
    term = d_ratios * ratios
    d_log = d_gamma * gamma + term.sum(dim=-1) - term.sum(dim=-2)
    expected = torch.flip(torch.cumsum(torch.flip(d_log, dims=(-1,)), dim=-1), dims=(-1,)) / alpha
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
