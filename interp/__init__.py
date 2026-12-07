"""Mechanistic interpretability, weight-diffing, Logit Lens tracer, and grounded English narrator."""

from interp.narrator import DeterministicNarrator, NarratorBackend
from interp.tracer import InferenceTracer, auto_semantic_masks_from_frame
from interp.weight_diff import analyze_weight_diff

__all__ = [
    "analyze_weight_diff",
    "InferenceTracer",
    "auto_semantic_masks_from_frame",
    "NarratorBackend",
    "DeterministicNarrator",
]
