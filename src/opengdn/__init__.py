"""Correctness-first PyTorch primitives for Gated Delta Networks."""

from .mixer import GatedDeltaMixer, GatedDeltaMixerState
from .reference import gated_delta

__all__ = ["GatedDeltaMixer", "GatedDeltaMixerState", "gated_delta"]
