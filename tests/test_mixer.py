import torch

from opengdn import GatedDeltaMixer


def test_mixer_shape_state_and_streaming_equivalence():
    torch.manual_seed(10)
    mixer = GatedDeltaMixer(d_model=12, num_heads=3, head_dim=4).eval()
    x = torch.randn(2, 8, 12)
    full, full_state = mixer(x, return_state=True)
    first, state = mixer(x[:, :3], return_state=True)
    second, state = mixer(x[:, 3:], state, return_state=True)
    assert full.shape == x.shape
    assert full_state.recurrent.shape == (2, 3, 4, 4)
    torch.testing.assert_close(torch.cat((first, second), dim=1), full)
    torch.testing.assert_close(state.recurrent, full_state.recurrent)
    torch.testing.assert_close(state.q_conv, full_state.q_conv)
    torch.testing.assert_close(state.k_conv, full_state.k_conv)
    torch.testing.assert_close(state.v_conv, full_state.v_conv)


def test_mixer_is_causal():
    torch.manual_seed(11)
    mixer = GatedDeltaMixer(d_model=8, num_heads=2).eval()
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[:, 4:] += 100
    output = mixer(x)
    changed_output = mixer(changed)
    torch.testing.assert_close(output[:, :4], changed_output[:, :4])


def test_mixer_backward_reaches_all_trainable_parameters():
    torch.manual_seed(12)
    mixer = GatedDeltaMixer(d_model=8, num_heads=2)
    x = torch.randn(2, 4, 8, requires_grad=True)
    mixer(x).square().mean().backward()
    assert x.grad is not None
    assert all(parameter.grad is not None for parameter in mixer.parameters())


def test_mixer_state_can_be_detached_at_bptt_boundary():
    mixer = GatedDeltaMixer(d_model=8, num_heads=2)
    _, state = mixer(torch.randn(1, 2, 8, requires_grad=True), return_state=True)
    assert state.recurrent.requires_grad
    assert not state.detach().recurrent.requires_grad


def test_chunkwise_mixer_matches_reference_mixer():
    torch.manual_seed(13)
    reference = GatedDeltaMixer(d_model=12, num_heads=3, backend="reference").eval().double()
    chunkwise = GatedDeltaMixer(d_model=12, num_heads=3, backend="chunkwise", chunk_size=3).eval().double()
    chunkwise.load_state_dict(reference.state_dict())
    x = torch.randn(2, 7, 12, dtype=torch.float64)
    reference_output, reference_state = reference(x, return_state=True)
    chunkwise_output, chunkwise_state = chunkwise(x, return_state=True)
    torch.testing.assert_close(chunkwise_output, reference_output, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(chunkwise_state.recurrent, reference_state.recurrent, rtol=1e-10, atol=1e-10)


def test_chunkwise_mixer_gradients_match_reference_mixer():
    torch.manual_seed(14)
    reference = GatedDeltaMixer(d_model=8, num_heads=2, backend="reference").double()
    chunkwise = GatedDeltaMixer(d_model=8, num_heads=2, backend="chunkwise", chunk_size=3).double()
    chunkwise.load_state_dict(reference.state_dict())

    def gradients(mixer):
        # Use the same input for each independently constructed autograd graph.
        x = input_data.detach().clone().requires_grad_()
        output, state = mixer(x, return_state=True)
        (output.square().mean() + state.recurrent.square().mean()).backward()
        return x.grad, {name: parameter.grad for name, parameter in mixer.named_parameters()}

    input_data = torch.randn(1, 7, 8, dtype=torch.float64)
    reference_x_grad, reference_grads = gradients(reference)
    chunkwise_x_grad, chunkwise_grads = gradients(chunkwise)
    torch.testing.assert_close(chunkwise_x_grad, reference_x_grad, rtol=1e-9, atol=1e-10)
    for name, gradient in chunkwise_grads.items():
        torch.testing.assert_close(gradient, reference_grads[name], rtol=1e-9, atol=1e-10)
