import pytest
import torch

from opengdn import gated_delta, gated_delta_chunkwise


def scalar_reference(q, k, v, alpha, beta, state):
    state = state.clone()
    outputs = []
    for b in range(q.shape[0]):
        row = []
        for t in range(q.shape[1]):
            heads = []
            for h in range(q.shape[2]):
                s = state[b, h]
                key = k[b, t, h]
                value = v[b, t, h]
                a = alpha[b, t, h]
                step = beta[b, t, h]
                state[b, h] = a * (s - step * torch.outer(s @ key, key)) + step * torch.outer(value, key)
                heads.append(state[b, h] @ q[b, t, h])
            row.append(torch.stack(heads))
        outputs.append(torch.stack(row))
    return torch.stack(outputs), state


def test_matches_scalar_reference_with_initial_state():
    torch.manual_seed(4)
    q = torch.randn(2, 4, 3, 2, dtype=torch.float64)
    k = torch.randn(2, 4, 3, 2, dtype=torch.float64)
    v = torch.randn(2, 4, 3, 5, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(2, 4, 3, dtype=torch.float64))
    beta = torch.sigmoid(torch.randn(2, 4, 3, dtype=torch.float64))
    state = torch.randn(2, 3, 5, 2, dtype=torch.float64)
    expected_output, expected_state = scalar_reference(q, k, v, alpha, beta, state)
    actual_output, actual_state = gated_delta(q, k, v, alpha, beta, state)
    torch.testing.assert_close(actual_output, expected_output)
    torch.testing.assert_close(actual_state, expected_state)


def test_streaming_partitions_match_full_output_and_state():
    torch.manual_seed(5)
    tensors = [torch.randn(2, 7, 2, 3, dtype=torch.float64) for _ in range(3)]
    q, k, v = tensors
    alpha = torch.sigmoid(torch.randn(2, 7, 2, dtype=torch.float64))
    beta = torch.sigmoid(torch.randn(2, 7, 2, dtype=torch.float64))
    initial = torch.randn(2, 2, 3, 3, dtype=torch.float64)
    full_output, full_state = gated_delta(q, k, v, alpha, beta, initial)

    output_a, state_a = gated_delta(q[:, :3], k[:, :3], v[:, :3], alpha[:, :3], beta[:, :3], initial)
    output_b, state_b = gated_delta(q[:, 3:], k[:, 3:], v[:, 3:], alpha[:, 3:], beta[:, 3:], state_a)
    torch.testing.assert_close(torch.cat((output_a, output_b), dim=1), full_output)
    torch.testing.assert_close(state_b, full_state)


@pytest.mark.parametrize("chunk_size", [1, 3, 8])
def test_chunkwise_matches_reference_for_outputs_and_state(chunk_size):
    torch.manual_seed(51)
    q = torch.randn(2, 13, 3, 4, dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn(2, 13, 3, 5, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(2, 13, 3, dtype=torch.float64))
    beta = torch.sigmoid(torch.randn(2, 13, 3, dtype=torch.float64))
    state = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    expected_output, expected_state = gated_delta(q, k, v, alpha, beta, state)
    actual_output, actual_state = gated_delta_chunkwise(q, k, v, alpha, beta, state, chunk_size=chunk_size)
    torch.testing.assert_close(actual_output, expected_output, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-10, atol=1e-10)


def test_chunkwise_gradients_match_reference():
    torch.manual_seed(52)
    base_inputs = (
        torch.randn(1, 7, 2, 3, dtype=torch.float64),
        torch.randn(1, 7, 2, 3, dtype=torch.float64),
        torch.randn(1, 7, 2, 4, dtype=torch.float64),
        torch.sigmoid(torch.randn(1, 7, 2, dtype=torch.float64)),
        torch.sigmoid(torch.randn(1, 7, 2, dtype=torch.float64)),
        torch.randn(1, 2, 4, 3, dtype=torch.float64),
    )

    def gradients(function):
        inputs = tuple(tensor.detach().requires_grad_() for tensor in base_inputs)
        output, final_state = function(*inputs)
        return torch.autograd.grad((output.square().mean() + final_state.square().mean()), inputs)

    expected = gradients(gated_delta)
    actual = gradients(lambda *args: gated_delta_chunkwise(*args, chunk_size=3))
    for actual_gradient, expected_gradient in zip(actual, expected):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-9, atol=1e-10)


def test_chunkwise_zero_alpha_uses_exact_reference_fallback():
    q = torch.randn(1, 3, 1, 2, dtype=torch.float64)
    k, v = torch.randn_like(q), torch.randn_like(q)
    alpha = torch.ones(1, 3, 1, dtype=torch.float64)
    alpha[:, 1] = 0
    beta = torch.full((1, 3, 1), 0.5, dtype=torch.float64)
    expected = gated_delta(q, k, v, alpha, beta)
    actual = gated_delta_chunkwise(q, k, v, alpha, beta, chunk_size=2)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)


def test_gradcheck_all_inputs_and_state():
    torch.manual_seed(6)
    inputs = tuple(
        tensor.requires_grad_()
        for tensor in (
            torch.randn(1, 2, 1, 2, dtype=torch.float64),
            torch.randn(1, 2, 1, 2, dtype=torch.float64),
            torch.randn(1, 2, 1, 2, dtype=torch.float64),
            torch.sigmoid(torch.randn(1, 2, 1, dtype=torch.float64)),
            torch.sigmoid(torch.randn(1, 2, 1, dtype=torch.float64)),
            torch.randn(1, 1, 2, 2, dtype=torch.float64),
        )
    )

    def function(*args):
        output, final_state = gated_delta(*args)
        return output, final_state

    assert torch.autograd.gradcheck(function, inputs, fast_mode=True)


def test_invalid_shapes_are_rejected():
    q = torch.randn(1, 2, 1, 3)
    with pytest.raises(ValueError, match="alpha and beta"):
        gated_delta(q, q, torch.randn(1, 2, 1, 3), torch.ones(1, 2, 1, 1), torch.ones(1, 2, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_matches_cpu_reference():
    torch.manual_seed(7)
    q = torch.randn(2, 5, 2, 4, dtype=torch.float64)
    k = torch.randn(2, 5, 2, 4, dtype=torch.float64)
    v = torch.randn(2, 5, 2, 3, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(2, 5, 2, dtype=torch.float64))
    beta = torch.sigmoid(torch.randn(2, 5, 2, dtype=torch.float64))
    state = torch.randn(2, 2, 3, 4, dtype=torch.float64)
    cpu_output, cpu_state = gated_delta(q, k, v, alpha, beta, state)
    gpu_output, gpu_state = gated_delta(*(tensor.cuda() for tensor in (q, k, v, alpha, beta, state)))
    torch.testing.assert_close(gpu_output.cpu(), cpu_output)
    torch.testing.assert_close(gpu_state.cpu(), cpu_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_chunkwise_bfloat16_cuda_is_finite_and_tracks_reference():
    torch.manual_seed(53)
    q = torch.nn.functional.normalize(torch.randn(1, 64, 2, 16, device="cuda", dtype=torch.bfloat16), dim=-1)
    k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1)
    v = torch.randn_like(q)
    alpha = torch.sigmoid(torch.randn(1, 64, 2, device="cuda", dtype=torch.bfloat16) + 2)
    beta = torch.sigmoid(torch.randn(1, 64, 2, device="cuda", dtype=torch.bfloat16))
    reference_output, reference_state = gated_delta(q, k, v, alpha, beta)
    chunkwise_output, chunkwise_state = gated_delta_chunkwise(q, k, v, alpha, beta, chunk_size=32)
    assert torch.isfinite(chunkwise_output).all()
    assert torch.isfinite(chunkwise_state).all()
    torch.testing.assert_close(chunkwise_output, reference_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(chunkwise_state, reference_state, rtol=2e-2, atol=2e-2)
