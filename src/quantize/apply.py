"""Apply pre-computed AWQ search results to a model.

Reference: awq/quantize/pre_quant.py (apply_awq) in llm-awq.
"""

from typing import Dict

import torch.nn as nn

from .auto_scale import apply_scale
from .auto_clip import apply_clip

__all__ = ["apply_awq"]


def apply_awq(model: nn.Module, awq_results: Dict[str, list]) -> None:
    """Apply AWQ scaling and clipping to the model's weights in-place.

    Args:
        model: The HuggingFace CausalLM with FP16 weights.
        awq_results: A dict with keys ``"scale"`` and ``"clip"`` as
            produced by :func:`run_awq`.
    """
    apply_scale(model, awq_results["scale"])
    apply_clip(model, awq_results["clip"])
