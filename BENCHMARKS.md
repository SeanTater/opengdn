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

## What this establishes

- The reference is numerically usable at Nanochat-relevant head dimensions.
- Latency and backward activation memory grow approximately linearly with
  sequence length, matching the explicit token recurrence.
- Fine differences between operator and mixer backward timings are not
  interpretable under GPU contention. Repeat on an idle GPU before judging
  small deltas.

## Optimization order

1. Add an opt-in `torch.compile` profile and parity suite. It may remove Python
   dispatch/fuse elementwise work without changing recurrence semantics.
2. Implement the paper's chunkwise algorithm as a second, tested PyTorch
   backend. Compare its output/gradients to `gated_delta` before timing it.
3. Use that backend as the specification for a Triton/CUDA forward kernel and
   a recompute-aware custom backward, retaining the eager path as the oracle.

Run the baseline with:

```bash
uv run --extra dev python benchmarks/profile_reference.py
```
