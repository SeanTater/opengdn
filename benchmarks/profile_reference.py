"""Directional CUDA profile for OpenGDN's eager reference backend.

This reports CUDA-event median latency, token throughput, and incremental peak
memory for the core operator and full mixer. It is deliberately a baseline,
not a benchmark claim: use an otherwise idle GPU and more repetitions before
comparing backends.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass

import torch

from opengdn import GatedDeltaMixer, gated_delta, gated_delta_chunkwise, gated_delta_triton, resolve_backend


@dataclass
class Result:
    name: str
    sequence_length: int
    direction: str
    median_ms: float
    tokens_per_second: float
    peak_mib: float


def measure(name: str, sequence_length: int, direction: str, batch_size: int, fn, warmup: int, repeats: int) -> Result:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    base_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    median_ms = statistics.median(times)
    peak_mib = (torch.cuda.max_memory_allocated() - base_memory) / 2**20
    return Result(name, sequence_length, direction, median_ms, batch_size * sequence_length / (median_ms / 1e3), peak_mib)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--backend", choices=("reference", "chunkwise", "triton"), default="reference")
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--key-dim", type=int, default=128)
    parser.add_argument("--value-dim", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=4,
                        help="Triton boundary-state checkpoint period in chunks")
    parser.add_argument("--compile", action="store_true", help="profile torch.compile steady state; warmups absorb compile time")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this profiling harness")

    torch.manual_seed(0)
    device, dtype = torch.device("cuda"), torch.bfloat16
    heads, key_dim = args.heads, args.key_dim
    value_dim = args.value_dim if args.value_dim is not None else key_dim
    d_model = heads * key_dim
    operator = {"reference": gated_delta, "chunkwise": gated_delta_chunkwise, "triton": gated_delta_triton}[args.backend]
    operator_kwargs = {} if args.backend == "reference" else {"chunk_size": 64}
    if args.backend == "triton":
        operator_kwargs["checkpoint_interval"] = args.checkpoint_interval

    def operator_call(q, k, v, alpha, beta):
        return operator(q, k, v, alpha, beta, **operator_kwargs)

    compile_ms = 0.0
    if args.compile:
        compile_start = time.perf_counter()
        operator_call = torch.compile(operator_call)
        # Trigger compilation separately from steady-state timing.
        probe = torch.randn(1, 64, heads, key_dim, device=device, dtype=dtype)
        operator_call(probe, probe, torch.randn(1, 64, heads, value_dim, device=device, dtype=dtype),
                      torch.full((1, 64, heads), 0.5, device=device, dtype=dtype),
                      torch.full((1, 64, heads), 0.5, device=device, dtype=dtype))
        torch.cuda.synchronize()
        compile_ms = (time.perf_counter() - compile_start) * 1e3
    results = []
    for length in args.lengths:
        q = torch.randn(args.batch_size, length, heads, key_dim, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn(args.batch_size, length, heads, value_dim, device=device, dtype=dtype)
        alpha = torch.sigmoid(torch.randn(args.batch_size, length, heads, device=device)).to(dtype)
        beta = torch.sigmoid(torch.randn(args.batch_size, length, heads, device=device)).to(dtype)
        results.append(measure("operator", length, "forward", args.batch_size, lambda: operator_call(q, k, v, alpha, beta), args.warmup, args.repeats))

        q, k, v = (tensor.detach().requires_grad_() for tensor in (q, k, v))
        alpha, beta = (tensor.detach().requires_grad_() for tensor in (alpha, beta))
        def operator_backward():
            output, state = operator_call(q, k, v, alpha, beta)
            (output.float().mean() + state.float().mean()).backward()
            for tensor in (q, k, v, alpha, beta):
                tensor.grad = None
        results.append(measure("operator", length, "forward+backward", args.batch_size, operator_backward, args.warmup, args.repeats))

        if value_dim != key_dim:
            # The public mixer uses one head width for Q/K/V; the core operator
            # above is the independent-width benchmark.
            continue
        mixer = GatedDeltaMixer(d_model=d_model, num_heads=heads, backend=args.backend,
                                checkpoint_interval=args.checkpoint_interval).to(device=device, dtype=dtype)
        if args.compile:
            mixer = torch.compile(mixer)
        x = torch.randn(args.batch_size, length, d_model, device=device, dtype=dtype)
        results.append(measure("mixer", length, "forward", args.batch_size, lambda: mixer(x), args.warmup, args.repeats))

        x = x.detach().requires_grad_()
        def mixer_backward():
            mixer(x).float().mean().backward()
            mixer.zero_grad(set_to_none=True)
            x.grad = None
        results.append(measure("mixer", length, "forward+backward", args.batch_size, mixer_backward, args.warmup, args.repeats))

    mode = "compile steady-state" if args.compile else "eager"
    fallback = resolve_backend(q, k, v, alpha, beta, backend=args.backend) if args.backend == "triton" else None
    fallback_text = "n/a" if fallback is None else ("no" if fallback.uses_triton else f"yes: {fallback.reason}")
    print(f"GPU: {torch.cuda.get_device_name()} | torch={torch.__version__} | backend={args.backend} | mode={mode} | dtype={dtype} | batch={args.batch_size}")
    print(f"Triton fallback: {fallback_text} | compile setup ms: {compile_ms:.1f}")
    print("| component | T | direction | median ms | tok/s | incremental peak MiB |")
    print("|---|---:|---|---:|---:|---:|")
    for result in results:
        print(
            f"| {result.name} | {result.sequence_length} | {result.direction} | {result.median_ms:.2f} | "
            f"{result.tokens_per_second:,.0f} | {result.peak_mib:.1f} |"
        )


if __name__ == "__main__":
    main()
