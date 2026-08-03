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

## 2026-08-03: native Triton admission screen

The new opt-in `triton` backend uses native CUDA BF16 kernels for forward,
chunk replay, and first-order reverse mode. It was compared against the
chunkwise backend with the same CUDA-event harness (five repetitions after two
warmups). The GPU was *not idle*: a Nanochat trainer occupied 10.7 / 32.6 GiB
and reported 100% utilization, so these numbers clear the speed screen but do
not yet constitute final promotion evidence.

| shape | component | chunkwise F+B ms | Triton F+B ms | speedup |
|---|---|---:|---:|---:|
| B=4, H=6, K=V=128, T=512 | operator | 41.49 | 8.61 | 4.82x |
| B=4, H=6, K=V=128, T=512 | mixer | 42.31 | 11.89 | 3.56x |
| B=1, H=1, K=V=512, T=512 | operator | 40.62 | 12.19 | 3.33x |
| B=1, H=1, K=V=512, T=512 | mixer | 40.94 | 12.70 | 3.22x |

The requested 1.5x end-to-end mixer gate passes in this contention screen.
Run the same paired commands on an idle GPU before treating the backend as
promoted; the Triton mixer currently uses more peak memory because reverse-mode
replay holds FP32 per-token state scratch.

Run the baseline with:

```bash
uv run --extra dev python benchmarks/profile_reference.py
```

### d12 Nanochat adapter smoke under contention

The isolated adapter smoke was run through Nanochat's actual GPT loss and
optimizer path with all twelve d12/768 attention modules replaced by OpenGDN
Triton mixers: BF16, six heads, batch 8, sequence length 2048, and a median of
the second and third optimizer steps. It measured **21,020 tok/s**
(`779.45 ms` per 16,384-token step).

At sampling, an unrelated Nanochat trainer used 10.7 / 32.6 GiB and the GPU
reported 100% utilization. This is 35.0% of the 60k contended target and 15.0%
of the 140k idle target. Saving every chunk boundary
(`--checkpoint-interval=1`) raised the same smoke to **23,538 tok/s**
(`696.06 ms`), or 39.2% of the contended target, at the expected higher saved-
state memory cost. Removing 64-token input copies and using full-sequence
gradient offsets raised it again to **23,763 tok/s** (`689.46 ms`), while also
adding a multi-batch gradient-parity check. It is therefore a useful end-to-end
reality check, not an admission pass. The long-shape chunkwise comparison was
not usable: its BF16 gradient path became non-finite during the same smoke.

### d12 CUDA attribution

An optional `--profile` smoke run at the same d12 shape reported 657.9 ms of
summed self CUDA time for one measured optimizer step. OpenGDN's Triton work
was **64.1%** of it: `_backward_kernel` 278.6 ms (42.4%), `_replay_kernel`
85.0 ms (12.9%), and `_forward_kernel` 56.1 ms (8.5%). The largest non-GDN
entry was matrix multiplication at 76.2 ms (11.6%); copies and concatenations
were 34.7 ms (5.3%) and 30.8 ms (4.7%). This confirms that reverse/replay is
the dominant systems bottleneck, not surrounding Nanochat work.
