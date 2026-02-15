"""Weight clipping optimisation via MSE minimisation.

For each linear layer, searches for an optimal maximum weight magnitude
(per group) that minimises the reconstruction error between the original
and pseudo-quantized outputs.

Reference: awq/quantize/auto_clip.py in the upstream llm-awq repository.
"""

import gc
import logging
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .tensor_quant import pseudo_quantize_tensor

logger = logging.getLogger(__name__)

__all__ = ["auto_clip_block", "apply_clip"]


@torch.no_grad()
def _auto_clip_layer(
    w: torch.Tensor,
    input_feat: torch.Tensor,
    n_bit: int,
    q_config: dict,
    n_grid: int = 20,
    max_shrink: float = 0.5,
    n_sample_token: int = 512,
) -> torch.Tensor:
    """Find optimal per-group clipping ranges for a single weight matrix."""
    assert w.dim() == 2
    group_size = q_config["q_group_size"] if q_config["q_group_size"] > 0 else w.shape[1]

    input_feat = input_feat.view(-1, input_feat.shape[-1])
    input_feat = input_feat.reshape(1, input_feat.shape[0], -1, group_size)
    input_feat = input_feat[:, 0 :: input_feat.shape[1] // n_sample_token]
    w = w.reshape(w.shape[0], 1, -1, group_size)

    oc_batch_size = 256 if w.shape[0] % 256 == 0 else 64
    assert w.shape[0] % oc_batch_size == 0

    w_all = w
    best_max_val_all = []

    for i_b in range(w.shape[0] // oc_batch_size):
        w = w_all[i_b * oc_batch_size : (i_b + 1) * oc_batch_size]
        org_max_val = w.abs().amax(dim=-1, keepdim=True)
        best_max_val = org_max_val.clone()
        min_errs = torch.ones_like(org_max_val) * 1e9
        input_feat = input_feat.to(w.device)
        org_out = (input_feat * w).sum(dim=-1)

        for i_s in range(int(max_shrink * n_grid)):
            max_val = org_max_val * (1 - i_s / n_grid)
            min_val = -max_val
            cur_w = torch.clamp(w, min_val, max_val)
            q_w = pseudo_quantize_tensor(cur_w, n_bit=n_bit, **q_config)
            cur_out = (input_feat * q_w).sum(dim=-1)
            err = (cur_out - org_out).pow(2).mean(dim=1).view(min_errs.shape)
            del cur_w, cur_out
            cur_best_idx = err < min_errs
            min_errs[cur_best_idx] = err[cur_best_idx]
            best_max_val[cur_best_idx] = max_val[cur_best_idx]

        best_max_val_all.append(best_max_val)

    best_max_val = torch.cat(best_max_val_all, dim=0)
    del input_feat, org_out
    gc.collect()
    torch.cuda.empty_cache()
    return best_max_val.squeeze(1)


@torch.no_grad()
def auto_clip_block(
    module: nn.Module,
    w_bit: int,
    q_config: dict,
    input_feat: Dict[str, torch.Tensor],
) -> List[Tuple[str, torch.Tensor]]:
    """Search for optimal weight clipping for all linear layers in a block.

    Args:
        module: A single transformer decoder layer.
        w_bit: Target quantization bit-width.
        q_config: Quantization config (``zero_point``, ``q_group_size``).
        input_feat: Cached input activations per linear layer.

    Returns:
        A list of ``(layer_name, max_val_tensor)`` tuples.
    """
    named_linears = {
        name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)
    }

    clip_list: List[Tuple[str, torch.Tensor]] = []
    for name, linear in named_linears.items():
        # Skip Q/K projections — clipping interferes with attention scores.
        if any(kw in name for kw in ["q_", "k_", "query", "key", "Wqkv"]):
            continue
        linear.cuda()
        max_val = _auto_clip_layer(
            linear.weight, input_feat[name], n_bit=w_bit, q_config=q_config
        )
        clip_list.append((name, max_val))
        linear.cpu()

    return clip_list


@torch.no_grad()
def apply_clip(
    module: nn.Module,
    clip_list: List[Tuple[str, torch.Tensor]],
) -> None:
    """Apply pre-computed clipping ranges to the model's weight tensors.

    Args:
        module: The model (or layer) whose weights will be clipped.
        clip_list: Output of :func:`auto_clip_block`.
    """
    from ..utils.module import get_op_by_name

    for name, max_val in clip_list:
        layer = get_op_by_name(module, name)
        layer.cuda()
        max_val = max_val.to(layer.weight.device).to(layer.weight.dtype)
        org_shape = layer.weight.shape
        layer.weight.data = layer.weight.data.reshape(*max_val.shape[:2], -1)
        layer.weight.data = torch.clamp(layer.weight.data, -max_val, max_val)
        layer.weight.data = layer.weight.data.reshape(org_shape)
        layer.cpu()
