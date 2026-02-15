"""AWQ search orchestrator — ``run_awq``.

Runs the full AWQ scale-and-clip search layer-by-layer through a
HuggingFace CausalLM model.  Produces a dict of ``{"scale": ..., "clip": ...}``
that can be saved and later applied to the model before quantization.

Reference: awq/quantize/pre_quant.py (run_awq) in the upstream llm-awq
repository.
"""

import functools
import gc
import logging
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from ..data.calibration import get_calib_dataset
from ..utils.module import append_str_prefix, get_op_name
from ..utils.model_layers import get_blocks, move_embed, get_named_linears
from .auto_scale import auto_scale_block, apply_scale
from .auto_clip import auto_clip_block, apply_clip

logger = logging.getLogger(__name__)

__all__ = ["run_awq"]


@torch.no_grad()
def run_awq(
    model: nn.Module,
    tokenizer,
    w_bit: int,
    q_config: dict,
    n_samples: int = 128,
    seqlen: int = 512,
    auto_scale: bool = True,
    mse_range: bool = True,
    calib_data: str = "pileval",
) -> Dict[str, list]:
    """Run the full AWQ scale-and-clip search over all transformer layers.

    Args:
        model: A HuggingFace CausalLM (e.g. ``LlamaForCausalLM``) on CPU.
        tokenizer: The corresponding HuggingFace tokenizer.
        w_bit: Target quantization bit-width (e.g. 4).
        q_config: Dict with ``"zero_point"`` (bool) and ``"q_group_size"``
            (int).
        n_samples: Number of calibration samples.
        seqlen: Sequence length / block size for calibration data.
        auto_scale: Whether to run the scaling search.
        mse_range: Whether to run the clipping search.
        calib_data: Calibration dataset name (``"pileval"``).

    Returns:
        A dict with keys ``"scale"`` and ``"clip"``, each a list of tuples
        that can be passed to :func:`apply_awq`.
    """
    layers = get_blocks(model)

    # Prepare calibration data
    samples = get_calib_dataset(
        tokenizer=tokenizer, dataset_name=calib_data,
        n_samples=n_samples, block_size=seqlen,
    )
    samples = torch.cat(samples, dim=0)

    inps: List[torch.Tensor] = []
    layer_kwargs: dict = {}

    layers[0] = layers[0].cuda()
    move_embed(model, "cuda")

    # Capture the input to the first layer using a hook-and-exit trick.
    class _Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps.append(inp)
            layer_kwargs.update(kwargs)
            raise ValueError

    layers[0] = _Catcher(layers[0])
    try:
        model(samples.to(next(model.parameters()).device))
    except ValueError:
        pass
    del samples
    layers[0] = layers[0].module
    first_inp = inps[0]

    layers[0] = layers[0].cpu()
    move_embed(model, "cpu")
    gc.collect()
    torch.cuda.empty_cache()

    awq_results: Dict[str, list] = {"scale": [], "clip": []}
    cur_inps = first_inp

    for i in tqdm(range(len(layers)), desc="Running AWQ search"):
        layer = layers[i]
        layer = layer.cuda()
        named_linears = get_named_linears(layer)

        # Collect input activations for every linear sub-layer.
        def _cache_input_hook(m, x, y, name, feat_dict):
            x = x[0].detach().cpu()
            feat_dict[name].append(x)

        input_feat: Dict[str, list] = defaultdict(list)
        handles = []
        for name in named_linears:
            handles.append(
                named_linears[name].register_forward_hook(
                    functools.partial(_cache_input_hook, name=name, feat_dict=input_feat)
                )
            )

        cur_inps = cur_inps.to(next(layer.parameters()).device)
        cur_inps = layer(cur_inps, **layer_kwargs)[0]

        for h in handles:
            h.remove()
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}
        torch.cuda.empty_cache()

        if auto_scale:
            scales_list = auto_scale_block(
                layer, layer_kwargs, w_bit=w_bit, q_config=q_config,
                input_feat=input_feat,
            )
            apply_scale(layers[i], scales_list, input_feat_dict=input_feat)
            awq_results["scale"] += append_str_prefix(
                scales_list, get_op_name(model, layer) + "."
            )
        torch.cuda.empty_cache()

        if mse_range:
            clip_list = auto_clip_block(
                layer, w_bit=w_bit, q_config=q_config, input_feat=input_feat,
            )
            apply_clip(layer, clip_list)
            awq_results["clip"] += append_str_prefix(
                clip_list, get_op_name(model, layer) + "."
            )

        layer = layer.cpu()
        del input_feat
        gc.collect()
        torch.cuda.empty_cache()

    return awq_results
