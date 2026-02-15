"""Model-level weight quantization (pseudo and real).

Pseudo quantization simulates the effect of INT4 rounding on FP16 weights
(for evaluation).  Real quantization actually packs weights into a compact
INT4 representation via the ``WQLinear`` module.

Reference: awq/quantize/quantizer.py in the upstream llm-awq repository.
"""

import gc
import logging
from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from ..utils.model_layers import get_blocks, get_named_linears
from ..utils.module import set_op_by_name
from .tensor_quant import pseudo_quantize_tensor
from .packing import WQLinear

logger = logging.getLogger(__name__)

__all__ = ["pseudo_quantize_model_weight", "real_quantize_model_weight"]


# ---------------------------------------------------------------------------
# Activation scaling (for Bloom, MPT, Falcon, etc.)
# ---------------------------------------------------------------------------

class ScaledActivation(nn.Module):
    def __init__(self, module: nn.Module, scales: torch.Tensor):
        super().__init__()
        self.act = module
        self.scales = nn.Parameter(scales.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x) / self.scales.view(1, 1, -1).to(x.device)


def _scale_activations(module: nn.Module) -> None:
    """Insert ScaledActivation wrappers for architectures that need them."""
    from transformers.models.bloom.modeling_bloom import BloomBlock

    param = next(module.parameters())
    dtype, device = param.dtype, param.device

    if isinstance(module, BloomBlock):
        if isinstance(module.mlp.gelu_impl, ScaledActivation):
            return
        c = module.mlp.dense_h_to_4h.out_features
        act = ScaledActivation(module.mlp.gelu_impl, torch.ones(c, dtype=dtype, device=device))
        set_op_by_name(module, "mlp.gelu_impl", act)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@torch.no_grad()
def pseudo_quantize_model_weight(
    model: nn.Module,
    w_bit: int,
    q_config: dict,
) -> None:
    """Simulate quantization on all linear layers (fake quantization).

    Weights are rounded to the nearest quantization level and then
    dequantized back to FP16, introducing quantization noise without
    actually packing to INT4.

    Args:
        model: The CausalLM model to quantize in-place.
        w_bit: Quantization bit-width.
        q_config: Dict with ``"zero_point"`` and ``"q_group_size"``.
    """
    layers = get_blocks(model)
    for i in tqdm(range(len(layers)), desc="Pseudo weight quantization"):
        named_linears = get_named_linears(layers[i])
        for name, m in named_linears.items():
            m.cuda()
            m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=w_bit, **q_config)
            m.cpu()


@torch.no_grad()
def real_quantize_model_weight(
    model: nn.Module,
    w_bit: int,
    q_config: dict,
    init_only: bool = False,
) -> None:
    """Replace all ``nn.Linear`` layers with packed INT4 ``WQLinear`` modules.

    Args:
        model: The CausalLM model to quantize in-place.
        w_bit: Quantization bit-width (must be 4).
        q_config: Dict with ``"zero_point"`` (must be True) and
            ``"q_group_size"``.
        init_only: If ``True``, only create empty ``WQLinear`` shells
            without quantizing weights (used for loading pre-quantized
            checkpoints).
    """
    assert q_config["zero_point"], "Only zero-point quantization is supported."

    layers = get_blocks(model)
    for i in tqdm(
        range(len(layers)),
        desc="Real weight quantization" + (" (init only)" if init_only else ""),
    ):
        layer = layers[i]
        named_linears = get_named_linears(layer)
        _scale_activations(layer)

        for name, module in named_linears.items():
            if init_only:
                q_linear = WQLinear.from_linear(module, w_bit, q_config["q_group_size"], True)
                q_linear.to(next(layer.parameters()).device)
                set_op_by_name(layer, name, q_linear)
            else:
                module.cuda()
                module.weight.data, scales, zeros = pseudo_quantize_tensor(
                    module.weight.data, n_bit=w_bit, get_scale_zp=True, **q_config
                )
                q_linear = WQLinear.from_linear(
                    module, w_bit, q_config["q_group_size"], False, scales, zeros
                )
                module.cpu()
                q_linear.to(next(layer.parameters()).device)
                set_op_by_name(layer, name, q_linear)
                torch.cuda.empty_cache()
                gc.collect()

    torch.cuda.empty_cache()
    gc.collect()
