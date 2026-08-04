"""Run an isolated GPU smoke test through Nanochat's real GPT loss path.

This is intentionally not a Nanochat benchmark: it replaces attention with
OpenGDN mixers in a tiny model. ``--task cyclic`` checks simple next-token
learning, while ``--task fixed-corpus`` repeats a fixed corpus of random token
documents and tests literal training-set memorization. Nanochat's checkout is
never modified.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from opengdn import GatedDeltaMixer


class GatedDeltaAttentionAdapter(nn.Module):
    """Match Nanochat's attention call signature while using an OpenGDN mixer."""

    def __init__(self, d_model: int, num_heads: int, *, backend: str = "reference", checkpoint_interval: int = 4) -> None:
        super().__init__()
        self.mixer = GatedDeltaMixer(d_model=d_model, num_heads=num_heads, conv_kernel_size=4,
                                     backend=backend, checkpoint_interval=checkpoint_interval)
        self.enabled = True

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        del ve, cos_sin, window_size
        if kv_cache is not None:
            raise NotImplementedError("this training smoke test does not exercise Nanochat KV-cache inference")
        if not self.enabled:
            return torch.zeros_like(x)
        return self.mixer(x)


def initialize_mixer(adapter: GatedDeltaAttentionAdapter, std: float) -> None:
    """Use Nanochat-like small projections and a neutral residual start."""
    mixer = adapter.mixer
    for projection in (mixer.q_proj, mixer.k_proj, mixer.v_proj, mixer.alpha_proj, mixer.beta_proj, mixer.gate_proj):
        nn.init.uniform_(projection.weight, -3**0.5 * std, 3**0.5 * std)
        nn.init.zeros_(projection.bias)
    for conv in (mixer.q_conv.conv, mixer.k_conv.conv, mixer.v_conv.conv):
        nn.init.uniform_(conv.weight, -0.05, 0.05)
        nn.init.zeros_(conv.bias)
    nn.init.zeros_(mixer.out_proj.weight)
    nn.init.zeros_(mixer.out_proj.bias)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nanochat-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--task", choices=("cyclic", "fixed-corpus"), default="cyclic")
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--backend", choices=("reference", "chunkwise", "triton"), default="triton")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--throughput-warmup", type=int, default=0)
    parser.add_argument("--checkpoint-interval", type=int, default=4)
    parser.add_argument("--profile", action="store_true",
                        help="print a CUDA profiler table for the first post-warmup optimizer step")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="capture fixed-shape forward/backward/optimizer steps (default: enabled)")
    parser.add_argument("--compiled-block-vjp", action=argparse.BooleanOptionalAction, default=True,
                        help="compile fixed 64-token GDN reverse blocks (default: enabled)")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="allow TF32 internal matrix products (default: enabled)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("the Nanochat smoke test requires CUDA")
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    if not args.compiled_block_vjp:
        os.environ["OPENGDN_DISABLE_COMPILED_BLOCK_VJP"] = "1"
        warnings.warn("--no-compiled-block-vjp opts out of OpenGDN's measured fast backward path.", RuntimeWarning)
    if args.tf32:
        torch.set_float32_matmul_precision("high")
    else:
        os.environ["OPENGDN_DISABLE_TF32"] = "1"
        warnings.warn("--no-tf32 opts out of OpenGDN's tensor-core acceleration.", RuntimeWarning)
    if not args.cuda_graph:
        warnings.warn("--no-cuda-graph leaves the fixed-shape GDN training step launch-bound.", RuntimeWarning)
    # This is a fixed d12 CUDA screen, so pay compilation once to select the
    # fastest generated GEMM/reduction kernels rather than carrying tuning
    # switches through the public mixer API.
    import torch._inductor.config as inductor_config
    inductor_config.max_autotune = True
    inductor_config.coordinate_descent_tuning = True

    sys.path.insert(0, str(args.nanochat_root))
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(20260803)
    device = torch.device("cuda")
    if args.width % args.heads:
        raise ValueError("--width must be divisible by --heads")
    config = GPTConfig(sequence_len=args.sequence_length, vocab_size=128, n_layer=args.depth,
                       n_head=args.heads, n_kv_head=args.heads, n_embd=args.width)
    # Nanochat deliberately constructs on meta then initializes real storage.
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    for block in model.transformer.h:
        adapter = GatedDeltaAttentionAdapter(config.n_embd, config.n_head, backend=args.backend,
                                             checkpoint_interval=args.checkpoint_interval).to(
            device=device, dtype=COMPUTE_DTYPE
        )
        initialize_mixer(adapter, config.n_embd**-0.5)
        block.attn = adapter
    model.train()
    # The smoke has one fixed B/T shape. Compile the surrounding Nanochat
    # glue once; the GDN autograd function remains the explicit CUDA kernel.
    model = torch.compile(model, dynamic=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0, capturable=args.cuda_graph, fused=True)
    positions = torch.arange(config.sequence_len, device=device).unsqueeze(0)
    # A fixed random corpus is deliberately harder than the cyclic task: the
    # next token is only determined by the document prefix, not the current
    # token alone. The first token identifies a document but later positions
    # require the recurrent path to retain prefix-specific state.
    corpus = torch.randint(config.vocab_size, (args.documents, config.sequence_len + 1), device=device)
    corpus[:, 0] = torch.arange(args.documents, device=device) % config.vocab_size
    graph = None
    static_tokens = static_targets = static_loss = None
    if args.cuda_graph:
        # The GDN operator has a fixed B/T/H contract in this screen.  Capture
        # its many reverse launches with the surrounding optimizer step; input
        # batches are copied into stable graph buffers before each replay.
        static_tokens = torch.empty((args.batch_size, config.sequence_len), device=device, dtype=torch.long)
        static_targets = torch.empty_like(static_tokens)
        if args.task == "fixed-corpus" and args.documents != args.batch_size:
            raise ValueError("--cuda-graph fixed-corpus requires --documents to equal --batch-size")
        if args.task == "cyclic":
            warm_starts = torch.randint(config.vocab_size, (args.batch_size, 1), device=device)
            static_tokens.copy_((warm_starts + positions) % config.vocab_size)
            static_targets.copy_((static_tokens + 1) % config.vocab_size)
        else:
            static_tokens.copy_(corpus[:, :-1])
            static_targets.copy_(corpus[:, 1:])
        # Populate lazy optimizer state, library workspaces, and the GDN
        # reverse after its initially-zero residual projection has updated.
        # This also ensures an optional compiled block VJP is never compiled
        # while CUDA graph capture is active. These are not reported steps.
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            warm_loss = model(static_tokens, static_targets)
            warm_loss.backward()
            optimizer.step()
            del warm_loss
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.graph.set_override_stale_capture_stream(True)
        with torch.cuda.graph(graph):
            static_loss = model(static_tokens, static_targets)
            static_loss.backward()
            optimizer.step()
    initial_loss = final_loss = gdn_grad_norm = float("nan")
    measured_ms: list[float] = []
    for step in range(args.steps):
        if args.task == "cyclic":
            starts = torch.randint(config.vocab_size, (args.batch_size, 1), device=device)
            tokens = (starts + positions) % config.vocab_size
            targets = (tokens + 1) % config.vocab_size
        else:
            # Nanochat's training loss uses ``view`` on targets, so provide
            # contiguous slices just as its packed dataloader does.
            tokens, targets = corpus[:, :-1].contiguous(), corpus[:, 1:].contiguous()
        profile_step = args.profile and step == args.throughput_warmup
        context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) \
            if profile_step else nullcontext()
        with context as profiler:
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if graph is None:
                start_event.record()
                optimizer.zero_grad(set_to_none=True)
                loss = model(tokens, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
                loss.backward()
                optimizer.step()
            else:
                assert static_tokens is not None and static_targets is not None and static_loss is not None
                # Feed graph-owned buffers before timing the optimizer graph;
                # data staging is not part of the backward-step measurement.
                static_tokens.copy_(tokens)
                static_targets.copy_(targets)
                start_event.record()
                graph.replay()
                loss = static_loss
            end_event.record()
            end_event.synchronize()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        gradient = model.transformer.h[0].attn.mixer.q_proj.weight.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError("OpenGDN query projection did not receive finite gradients")
        gdn_grad_norm = gradient.float().norm().item()
        if profile_step:
            print(profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=25))
        if step >= args.throughput_warmup:
            measured_ms.append(start_event.elapsed_time(end_event))
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()
        if step in {0, args.steps - 1} or (step + 1) % 10 == 0:
            print(f"step={step + 1:02d} loss={final_loss:.4f} gdn_q_grad_norm={gdn_grad_norm:.3e}")

    if not final_loss < initial_loss:
        raise RuntimeError(f"loss did not decrease: initial={initial_loss:.4f}, final={final_loss:.4f}")
    if args.task == "fixed-corpus":
        with torch.no_grad():
            tokens, targets = corpus[:, :-1].contiguous(), corpus[:, 1:].contiguous()
            logits = model(tokens)
            accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()
            fitted_loss = model(tokens, targets).item()
            adapters = [block.attn for block in model.transformer.h]
            for adapter in adapters:
                adapter.enabled = False
            lesioned_loss = model(tokens, targets).item()
            for adapter in adapters:
                adapter.enabled = True
        if final_loss >= 0.2 or accuracy < 0.95:
            raise RuntimeError(f"corpus was not memorized: loss={final_loss:.4f}, accuracy={accuracy:.3%}")
        print(
            f"PASS: memorized {args.documents} documents; initial_loss={initial_loss:.4f}, "
            f"final_loss={final_loss:.4f}, fitted_loss={fitted_loss:.4f}, lesioned_loss={lesioned_loss:.4f}, "
            f"token_accuracy={accuracy:.3%}, gdn_q_grad_norm={gdn_grad_norm:.3e}"
        )
    else:
        print(f"PASS: initial_loss={initial_loss:.4f}, final_loss={final_loss:.4f}, gdn_q_grad_norm={gdn_grad_norm:.3e}")
    if measured_ms:
        median_ms = statistics.median(measured_ms)
        tokens_per_second = args.batch_size * config.sequence_len / (median_ms / 1e3)
        print(f"throughput: backend={args.backend} depth={args.depth} width={args.width} "
              f"batch={args.batch_size} T={config.sequence_len} samples={len(measured_ms)} "
              f"median_step_ms={median_ms:.2f} range_ms={min(measured_ms):.2f}-{max(measured_ms):.2f} "
              f"median_tok/s={tokens_per_second:,.0f}")
        # A shared GPU is the intended screen.  Capture a point-in-time
        # contention annotation beside the multi-sample median, rather than
        # presenting an isolated fast sample as a promotion result.
        try:
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], text=True
            ).strip()
            processes = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True
            ).strip().splitlines()
            resident = "; ".join(processes) if processes else "none"
            print(f"gpu_screen: utilization_percent,memory_used_mib={gpu}; resident_compute_memory_mib={resident}")
        except (OSError, subprocess.CalledProcessError):
            print("gpu_screen: unavailable")


if __name__ == "__main__":
    main()
