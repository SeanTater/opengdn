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

## 2026-08-03: blocked extended-WY backward -- underflow fix, not promoted

The replay/history reverse was replaced with an exact 64-token extended-WY
VJP. CUDA parity passed for BF16 d12 head width (`K=V=128`) at `T=64`, `71`,
and `2048`, including a nonzero initial recurrent state; the full suite was
`31 passed`. The normal VJP recomputes a `64x64` unit-lower system and
`64x(K+V)` factors per batch/head block, and retains only FP32 chunk
boundaries. At B=8, H=6, K=V=128 this changes the old per-active-chunk replay
history from 192 MiB (`64*V*K`) to about 12.8 MiB of WY systems/factors; all 33
boundaries for T=2048 retain about 99 MiB.

The first blocked run was invalid: it formed ratios as `gamma_i / gamma_j`.
For valid small learned alphas, both FP32 cumulative products underflowed and
produced `0/0`, which selected a token-recurrence fallback for every active
block. Ratios now use differences of cumulative log-decays, so an underflowed
absolute boundary decay does not poison a finite causal ratio. The dedicated
underflow VJP test passes and the small smoke has zero fallback blocks.

The corrected contended d12 screen (B=8, T=2048, 12 layers) is finite and
decreases loss from 4.8534 to 1.6780. Its unprofiled median is **869.63 ms**
or **18,840 tok/s**. A profiler run reports 58.0 ms forward-kernel self CUDA,
18.4 ms solve self CUDA (768 calls, including solve VJPs), and 443.7 ms total
CUDA self time; the eager per-block PyTorch VJP still leaves 1.27 s CPU self
time in that profiled step. Thus the numerical regression is fixed, but this
implementation remains below both the prior atomic path (~23.8k tok/s under
its earlier contention) and the 60k tok/s promotion gate. A fused blocked VJP,
not a reversible-gate pivot, is the justified next optimization.

### Analytic blocked-VJP staging result

The nested per-block PyTorch autograd VJP was replaced with explicit adjoints
for the output/state equations, triangular solve, causal mask, Gram matrix,
RHS factors, and cumulative log-decays. This is the exact algebra required by
a future fused CUDA kernel, but it still dispatches the constituent batched
matrix operations from PyTorch. The same finite d12 smoke now runs at **747.92
ms**, or **21,906 tok/s**, with loss 4.8534 to 1.6780 and `31 passed` parity
tests. This recovers the eager-autograd regression but is not a 60k promotion
or a claim that the reverse is already Triton-fused.

### Native setup-kernel investigation

The d12 setup primitive now has a direct CUDA test: a 16x16 Triton tile builds
the 64-token log-decays and WY system within `2e-5` of FP32 algebra, including
multi-batch/head stride addressing. The initial NaNs were a concrete indexing
bug—the kernel used K's wide sequence stride when loading beta—not a tensor
core or reduction failure. As a standalone insertion this primitive reduced
throughput to 11.8k tok/s because it added two launches and materialized each
non-contiguous sequence chunk. It is deliberately not on the supported hot
path; it must be fused with RHS/factor production before reintegration. The
baseline after retaining only the verified primitive is 21,878 tok/s (`32
passed`).

The follow-up fused setup-plus-RHS kernel is also numerically validated on
strided 64-token views (now `33 passed`). Its isolated cost is only 0.087 ms
versus 0.059 ms for eager setup, but integrating it made the d12 step 1.14 s.
The profiler identified 134.6 ms CPU self time in the custom backward and 384
Triton setup launches: setup is not a profitable standalone phase. The kernel
is retained and tested as a building block, but the next integration must fold
it into a complete reverse block so it *replaces* launches rather than adding
one per 64-token chunk.

The first integrated reverse subphase is the 64-token gate VJP (ratio
adjoints, both reductions, reverse cumulative sum, and alpha division). Its
single-program Triton implementation matches the eager adjoint directly and
raises the same smoke from 21,878 to **22,220 tok/s** (`34 passed`). This is a
small but real 1.6% gain; it confirms that replacing several eager operations
with one native reverse phase is viable, although the matrix/solve side still
dominates the gap to 35k.

The post-solve RHS adjoint is now fused in 16x16 d12 tiles. In isolation it is
0.017 ms versus 0.047 ms for the eager factor updates. The short contention
screen is noisy (22,426 tok/s), while a longer two-step-warmup screen reached
**25,414 tok/s** at 644.68 ms/step with finite, decreasing loss. Treat the
latter as directional until repeated under the same GPU contention, but it
confirms the phase is beneficial rather than an algebraic or launch-cost
regression. The remaining gap is still the block matrix/solve adjoint.

For the widened 16x32 RHS tile, eight warps improved the longer screen to
**26,014 tok/s** (629.81 ms); 16 warps regressed to 25,064 tok/s. The d12
specialization therefore retains eight warps.

The analytic VJP now materializes each strided B/H FP32 chunk operand once
before its repeated matrix uses. This removes repeated implicit packing from
the BMM/native paths and remains finite with `34 passed`; current contended
multi-step samples are 25.7--25.9k tok/s, within the scheduler variance of
the preceding 26.0k screen. Keep this layout for the next matrix-adjoint
fusion, where a single dense layout is required anyway.

### 35k CUDA admission: passed

The highest-impact CUDA backend change was not the incomplete custom
matrix-adjoint kernel: profiling showed 1.02 s host time around 403 ms of CUDA
work, dominated by Python dispatch over 384 fixed 64-token reverse blocks.
The default d12 CUDA backend compiles that analytic block VJP with Inductor,
fusing its compact elementwise/copy work around the retained cuBLAS triangular
solves. The Nanochat smoke can then capture its fixed B=8/T=2048 training step
with `--cuda-graph`; capture required skipping synchronizing zero-alpha and
zero-cotangent checks while the known-positive d12 graph is being recorded.

On the contended RTX 5090, the command below passed the gate with a finite,
decreasing loss and a four-sample post-warmup median of **452.60 ms**, or
**36,200 tok/s** (range 451.60--454.76 ms):

```
uv run --extra dev --extra triton python examples/nanochat_smoke.py \
  --nanochat-root ../nanochat --backend triton --depth 12 --width 768 --heads 6 \
  --sequence-length 2048 --batch-size 8 --steps 6 --throughput-warmup 2
```

The screen reported 100% GPU utilization with two resident competing compute
processes using 16,508 MiB and 13,438 MiB respectively. Compiled CUDA BF16
operator parity (independent dimensions, tails, multi-batch gradients, and
d12 T=64/71/2048) passed; the full suite is `36 passed`. This clears the 35k
smoke gate with the compiled analytic CUDA path.

The failed matrix-adjoint extension and its switches were removed after this
admission: the compiled analytic VJP is both faster and easier to maintain.
The smoke defaults to compiled blocks, CUDA graph replay, and TF32. Explicit
slow opt-outs (`--no-compiled-block-vjp`, `--no-cuda-graph`, `--no-tf32`, or
the `OPENGDN_DISABLE_*` environment variables) emit performance warnings.

### 50k contended CUDA admission: passed

The remaining gap was generated CUDA kernel selection, not another public GDN
configuration. The fixed-shape smoke now enables Inductor's GEMM autotuner and
coordinate-descent tuning before it compiles the model and the 64-token VJP.
That one-time compile cost selects faster CUDA kernels while retaining the
same FP32 internal algebra and cuBLAS triangular solves.

With no external tuning environment variables, the standard B=8/T=2048/d12
smoke completed eight post-warmup samples at a **312.33 ms median**, or
**52,458 tok/s** (range 311.48--313.63), while the competing trainer retained
16,508 MiB and GPU utilization remained 100%. Loss was finite and decreased
from 1.6779 to 0.0015. This clears the 50k contended backward gate.
