# Directional performance baseline

This is the eager correctness reference, not an optimized implementation. The
numbers below are useful as a before-state for future work; they are not a
cross-project benchmark or a model-training throughput claim.

## 2026-08-03: contended RTX 5090

- GPU: NVIDIA GeForce RTX 5090, driver 595.71.05
- Runtime: PyTorch 2.13.0+cu130, BF16, batch 4
- Shape: `d_model=768`, 6 heads, `head_dim=128`
- Timing: CUDA-event median of 15 repetitions after 5 warmups
- Contention at sampling: 36% GPU utilization and 10.5 / 32.6 GiB occupied

| component | T | direction | median ms | tok/s | incremental peak MiB |
|---|---:|---|---:|---:|---:|
| operator | 128 | forward | 7.17 | 71,383 | 3.0 |
| operator | 128 | forward + backward | 46.70 | 10,964 | 201.0 |
| mixer | 128 | forward | 9.28 | 55,193 | 208.6 |
| mixer | 128 | forward + backward | 45.25 | 11,315 | 210.8 |
| operator | 512 | forward | 33.00 | 62,068 | 6.8 |
| operator | 512 | forward + backward | 193.35 | 10,592 | 801.0 |
| mixer | 512 | forward | 39.73 | 51,549 | 832.7 |
| mixer | 512 | forward + backward | 190.07 | 10,775 | 849.7 |

### Immediate paired chunkwise comparison

The following reference rerun and chunkwise run used the same command and
shape above, with the GPU fully busy and 16.3 / 32.6 GiB occupied at reference
sampling. They remain directional, but the backward/memory changes are large
enough to motivate a later idle-GPU confirmation.

| component | T | direction | reference ms | chunkwise ms | reference MiB | chunkwise MiB |
|---|---:|---|---:|---:|---:|---:|
| mixer | 128 | forward | 9.28 | 7.17 | 208.6 | 35.4 |
| mixer | 128 | forward + backward | 45.14 | 12.46 | 210.8 | 35.4 |
| mixer | 512 | forward | 41.60 | 21.56 | 832.7 | 134.4 |
| mixer | 512 | forward + backward | 190.67 | 42.26 | 849.7 | 140.0 |

### `torch.compile` screen on chunkwise

The compile screen used the chunkwise command above with `--compile`; warmups
excluded compilation time. The GPU was fully busy with 16.3 / 32.6 GiB already
occupied, so this is a directional rejection screen rather than a final
compiler benchmark.

| mixer | T | direction | eager chunkwise ms | compiled ms |
|---|---:|---|---:|---:|
| mixer | 128 | forward | 7.17 | 7.13 |
| mixer | 128 | forward + backward | 12.46 | 12.28 |
| mixer | 512 | forward | 21.56 | 23.78 |
| mixer | 512 | forward + backward | 42.26 | 44.23 |

## What this establishes

- The reference is numerically usable at Nanochat-relevant head dimensions.
- The reference latency and backward activation memory grow approximately
  linearly with sequence length, matching the explicit token recurrence.
- The chunkwise path substantially reduces the number of sequential Python
  steps and saved recurrence states. Its paired forward/backward baseline is
  3.6x faster at T=128 and 4.5x faster at T=512, with roughly 6x lower
  incremental peak memory; confirm these directional ratios on an idle GPU.
- Fine differences between forward-only timings remain uninterpretable under
  GPU contention.
- `torch.compile` did not produce a meaningful improvement in this screen and
  emitted Dynamo graph-break/recompile warnings around safety checks and mixed
  forward/backward grad modes. Do not promote compiler work ahead of a custom
  kernel based on this evidence.

## Optimization order

1. Use the chunkwise backend as the specification for a Triton/CUDA forward kernel and
   a recompute-aware custom backward, retaining the eager path as the oracle.

Run the baseline with:

```bash
uv run --extra dev python benchmarks/profile_reference.py
```
