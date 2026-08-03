"""Correctness-first PyTorch primitives for Gated Delta Networks."""

from .chunkwise import gated_delta_chunkwise
from .mixer import GatedDeltaMixer, GatedDeltaMixerState
from .reference import gated_delta

__all__ = ["GatedDeltaMixer", "GatedDeltaMixerState", "gated_delta", "gated_delta_chunkwise"]
