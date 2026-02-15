"""Activation-aware per-channel scaling search.

For each transformer block, this module searches for optimal per-channel
scaling factors that minimise the output error *after* weight quantization.
The search is a grid search over scaling ratios applied to the activation
magnitude profile.

Reference: awq/quantize/auto_scale.py in the upstream llm-awq repository.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.bloom.modeling_bloom import BloomBlock, BloomGelu
from transformers.activations import GELUActivation

try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm, Qwen2DecoderLayer
except ImportError:
    Qwen2RMSNorm = None
    Qwen2DecoderLayer = None

from ..utils.module import get_op_by_name, get_op_name, set_op_by_name
from .tensor_quant import pseudo_quantize_tensor

logger = logging.getLogger(__name__)

__all__ = ["auto_scale_block", "apply_scale"]


# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _get_act_scale(x: torch.Tensor) -> torch.Tensor:
    return x.abs().view(-1, x.shape[-1]).mean(0)


@torch.no_grad()
def _scale_ln_fcs(
    ln: nn.Module,
    fcs: List[nn.Linear],
    scales: torch.Tensor,
) -> None:
    """Absorb *scales* into a LayerNorm and its downstream linear layers."""
    scales = scales.to(ln.weight.device).to(ln.weight.dtype)
    ln.weight.div_(scales)
    if hasattr(ln, "bias") and ln.bias is not None:
        ln.bias.div_(scales)
    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))


@torch.no_grad()
def _scale_fc_fc(
    fc1: nn.Linear,
    fc2: nn.Linear,
    scales: torch.Tensor,
) -> None:
    """Absorb *scales* between two consecutive linear layers."""
    scales = scales.to(fc1.weight.device).to(fc1.weight.dtype)
    fc1.weight[-scales.size(0) :].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))
    fc2.weight.mul_(scales.view(1, -1))


@torch.no_grad()
def _scale_gelu_fc(
    gelu: nn.Module,
    fc: nn.Linear,
    scales: torch.Tensor,
) -> None:
    fc.weight.mul_(scales.view(1, -1).to(fc.weight.device).to(fc.weight.dtype))


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------

class ScaledActivation(nn.Module):
    """Wraps an activation function and divides its output by learned scales."""

    def __init__(self, module: nn.Module, scales: torch.Tensor):
        super().__init__()
        self.act = module
        self.scales = nn.Parameter(scales.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x) / self.scales.view(1, 1, -1).to(x.device)


@torch.no_grad()
def auto_scale_block(
    module: nn.Module,
    module_kwargs: dict,
    w_bit: int,
    q_config: dict,
    input_feat: Dict[str, torch.Tensor],
    n_grid: int = 20,
) -> List[Tuple]:
    """Search for optimal per-channel scales for every linear layer in a block.

    Args:
        module: A single transformer decoder layer.
        module_kwargs: Keyword arguments forwarded to the layer's forward
            method (e.g. ``attention_mask``, ``position_ids``).
        w_bit: Target quantization bit-width.
        q_config: Quantization config dict with keys ``zero_point`` and
            ``q_group_size``.
        input_feat: Mapping from linear-layer name to its cached input
            activations ``[n_tokens, hidden_dim]``.
        n_grid: Number of grid points for the scaling-ratio search.

    Returns:
        A list of ``(prev_op_name, (layer_name, ...), scales)`` tuples.
    """

    def w_quantize_func(p: torch.Tensor) -> torch.Tensor:
        if w_bit is None:
            return p
        return pseudo_quantize_tensor(p, n_bit=w_bit, **q_config).detach()

    kw = dict(module_kwargs)
    kw.pop("use_cache", None)

    def _search_module_scale(block, linears2scale, x, kwargs=None):
        kwargs = kwargs or {}
        x = x.to(next(block.parameters()).device)
        with torch.no_grad():
            org_out = block(x, **kwargs)
            if isinstance(org_out, tuple):
                org_out = org_out[0]

        x_max = _get_act_scale(x)
        best_error = float("inf")
        best_scales = None

        org_sd = {k: v.cpu() for k, v in block.state_dict().items()}
        for ratio_idx in range(n_grid):
            ratio = ratio_idx / n_grid
            scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
            scales = scales / (scales.max() * scales.min()).sqrt()
            for fc in linears2scale:
                fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))
                fc.weight.data = w_quantize_func(fc.weight.data) / scales.view(1, -1)
            out = block(x, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            loss = (org_out - out).float().pow(2).mean().item()
            if loss < best_error:
                best_error = loss
                best_scales = scales
            block.load_state_dict(org_sd)

        assert best_scales is not None, "Scale search failed — all ratios produced NaN."
        return best_scales.view(-1).detach()

    def _auto_get_scale(prev_op, layers, inp, module2inspect=None, kwargs=None):
        if module2inspect is None:
            assert len(layers) == 1
            module2inspect = layers[0]
        scales = _search_module_scale(module2inspect, layers, inp, kwargs)
        scales = scales.detach().cpu()
        return (
            get_op_name(module, prev_op),
            tuple(get_op_name(module, m) for m in layers),
            scales,
        )

    scales_list: List[Tuple] = []

    if isinstance(module, OPTDecoderLayer):
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn_layer_norm,
                layers=[module.self_attn.q_proj, module.self_attn.k_proj, module.self_attn.v_proj],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=kw,
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn.v_proj,
                layers=[module.self_attn.out_proj],
                inp=input_feat["self_attn.out_proj"],
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.final_layer_norm,
                layers=[module.fc1],
                inp=input_feat["fc1"],
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.fc1,
                layers=[module.fc2],
                inp=input_feat["fc2"],
            )
        )

    elif isinstance(module, (LlamaDecoderLayer,)) or (
        Qwen2DecoderLayer is not None and isinstance(module, Qwen2DecoderLayer)
    ):
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.self_attn.q_proj, module.self_attn.k_proj, module.self_attn.v_proj],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=kw,
            )
        )
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat["self_attn.o_proj"],
                )
            )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )

    elif isinstance(module, BloomBlock):
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.self_attention.query_key_value],
                inp=input_feat["self_attention.query_key_value"],
                module2inspect=module,
                kwargs=kw,
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.dense_h_to_4h],
                inp=input_feat["mlp.dense_h_to_4h"],
                module2inspect=module,
                kwargs=kw,
            )
        )
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.gelu_impl,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )

    else:
        raise NotImplementedError(f"{type(module)} not supported yet.")

    return scales_list


def apply_scale(
    module: nn.Module,
    scales_list: List[Tuple],
    input_feat_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Apply pre-computed scales to a model or layer.

    Args:
        module: The model (or layer) whose sub-modules will be modified.
        scales_list: Output of :func:`auto_scale_block` — a list of
            ``(prev_op_name, layer_names, scales)`` tuples.
        input_feat_dict: If given, the cached input features are also
            rescaled (used when clipping follows scaling).
    """
    for prev_op_name, layer_names, scales in scales_list:
        prev_op = get_op_by_name(module, prev_op_name)
        layers = [get_op_by_name(module, name) for name in layer_names]

        prev_op.cuda()
        for layer in layers:
            layer.cuda()
        scales = scales.cuda()

        if isinstance(prev_op, nn.Linear):
            assert len(layers) == 1
            _scale_fc_fc(prev_op, layers[0], scales)
        elif isinstance(prev_op, nn.LayerNorm) or isinstance(prev_op, LlamaRMSNorm) or (
            Qwen2RMSNorm is not None and isinstance(prev_op, Qwen2RMSNorm)
        ):
            _scale_ln_fcs(prev_op, layers, scales)
        elif isinstance(prev_op, (nn.GELU, BloomGelu, GELUActivation, nn.SiLU)):
            new_module = ScaledActivation(prev_op, scales)
            set_op_by_name(module, prev_op_name, new_module)
            _scale_gelu_fc(prev_op, layers[0], scales)
        else:
            raise NotImplementedError(f"prev_op {type(prev_op)} not supported yet!")

        if input_feat_dict is not None:
            for layer_name in layer_names:
                inp = input_feat_dict[layer_name]
                inp.div_(scales.view(1, -1).to(inp.device).to(inp.dtype))

        prev_op.cpu()
        for layer in layers:
            layer.cpu()
        scales.cpu()
