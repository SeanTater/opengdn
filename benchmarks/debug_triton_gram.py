"""Minimal SM120 Triton Gram probes; run directly while validating tile layouts."""

import torch
import triton
import triton.language as tl


@triton.jit
def scalar_dot(x, y, out, STRIDE: tl.constexpr):
    pid = tl.program_id(0)
    dims = tl.arange(0, 128)
    left = tl.load(x + pid * STRIDE + dims).to(tl.float32)
    right = tl.load(y + pid * STRIDE + dims).to(tl.float32)
    tl.store(out + pid, tl.sum(left * right, axis=0))


@triton.jit
def tile_dot(x, y, out, STRIDE: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    value = tl.zeros((16, 16), tl.float32)
    for offset in tl.static_range(0, 128, 16):
        dims = offset + tl.arange(0, 16)
        left = tl.load(x + rows[:, None] * STRIDE + dims[None, :]).to(tl.float32)
        right = tl.load(y + cols[:, None] * STRIDE + dims[None, :]).to(tl.float32)
        value += tl.sum(left[:, None, :] * right[None, :, :], axis=2)
    tl.store(out + rows[:, None] * 16 + cols[None, :], value)


@triton.jit
def strided_tile_dot(x, out, STRIDE_B: tl.constexpr, STRIDE_T: tl.constexpr, H: tl.constexpr):
    pid = tl.program_id(0)
    block = pid // 16
    tile = pid - block * 16
    rows = (tile // 4) * 16 + tl.arange(0, 16)
    cols = (tile - (tile // 4) * 4) * 16 + tl.arange(0, 16)
    b = block // H
    h = block - b * H
    value = tl.zeros((16, 16), tl.float32)
    for offset in tl.static_range(0, 128, 16):
        dims = offset + tl.arange(0, 16)
        left = tl.load(x + b * STRIDE_B + rows[:, None] * STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
        right = tl.load(x + b * STRIDE_B + cols[:, None] * STRIDE_T + h * 128 + dims[None, :]).to(tl.float32)
        value += tl.sum(left[:, None, :] * right[None, :, :], axis=2)
    tl.store(out + (block * 64 + rows[:, None]) * 64 + cols[None, :], value)


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    scalar = torch.empty(16, device="cuda", dtype=torch.float32)
    tile = torch.empty(16, 16, device="cuda", dtype=torch.float32)
    scalar_dot[(16,)](x, x, scalar, STRIDE=128)
    tile_dot[(1,)](x, x, tile, STRIDE=128, num_warps=4)
    expected = x.float() @ x.float().T
    print("scalar", (scalar - expected.diag()).abs().max().item())
    print("tile", (tile - expected).abs().max().item(), "finite", torch.isfinite(tile).all().item())
    sequence = torch.randn(2, 64, 3, 128, device="cuda", dtype=torch.bfloat16)
    strided = torch.empty(2 * 3, 64, 64, device="cuda", dtype=torch.float32)
    strided_tile_dot[(2 * 3 * 16,)](sequence, strided, STRIDE_B=sequence.stride(0), STRIDE_T=sequence.stride(1), H=3, num_warps=4)
    expected_strided = sequence.transpose(1, 2).float() @ sequence.transpose(1, 2).float().transpose(-1, -2)
    print("strided", (strided.view(2, 3, 64, 64) - expected_strided).abs().max().item(), "finite", torch.isfinite(strided).all().item())


if __name__ == "__main__":
    main()
