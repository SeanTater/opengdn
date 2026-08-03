"""Full-sequence and exact streaming use of GatedDeltaMixer."""

import torch

from opengdn import GatedDeltaMixer


def main() -> None:
    torch.manual_seed(0)
    mixer = GatedDeltaMixer(d_model=64, num_heads=4).eval()
    x = torch.randn(2, 12, 64)

    full, full_state = mixer(x, return_state=True)
    first, state = mixer(x[:, :5], return_state=True)
    second, state = mixer(x[:, 5:], state=state, return_state=True)
    streamed = torch.cat((first, second), dim=1)

    torch.testing.assert_close(streamed, full)
    torch.testing.assert_close(state.recurrent, full_state.recurrent)
    torch.testing.assert_close(state.q_conv, full_state.q_conv)
    torch.testing.assert_close(state.k_conv, full_state.k_conv)
    torch.testing.assert_close(state.v_conv, full_state.v_conv)
    print("streaming continuation matches full sequence")


if __name__ == "__main__":
    main()
