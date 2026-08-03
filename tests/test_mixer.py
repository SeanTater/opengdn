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
