"""Correctness-first PyTorch primitives for Gated Delta Networks."""

from .chunkwise import gated_delta_chunkwise
from .mixer import GatedDeltaMixer, GatedDeltaMixerState
from .reference import gated_delta
from .triton import BackendResolution, gated_delta_triton, resolve_backend

__all__ = [
    "BackendResolution",
    "GatedDeltaMixer",
    "GatedDeltaMixerState",
    "gated_delta",
    "gated_delta_chunkwise",
    "gated_delta_triton",
    "resolve_backend",
]
