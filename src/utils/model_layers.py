"""Helpers to locate transformer blocks, embeddings, and linear layers.

Supports LLaMA, Qwen2, OPT, Bloom, MPT, Falcon, and other HuggingFace
CausalLM architectures.

Reference: awq/quantize/pre_quant.py (get_blocks, move_embed,
get_named_linears) in the upstream llm-awq repository.
"""

from typing import Dict

import torch.nn as nn

from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.bloom.modeling_bloom import BloomForCausalLM

try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
except ImportError:
    Qwen2ForCausalLM = None  # type: ignore[misc]


def get_blocks(model: nn.Module) -> nn.ModuleList:
    """Return the list of transformer decoder layers from *model*."""
    class_name = model.__class__.__name__

    if class_name in ("LlamaForCausalLM",) or (
        Qwen2ForCausalLM is not None and isinstance(model, Qwen2ForCausalLM)
    ):
        return model.model.layers
    elif isinstance(model, OPTForCausalLM):
        return model.model.decoder.layers
    elif isinstance(model, BloomForCausalLM):
        return model.transformer.h
    elif "mpt" in str(model.__class__).lower():
        return model.transformer.blocks
    elif "falcon" in str(model.__class__).lower():
        return model.transformer.h
    elif "bigcode" in str(model.__class__).lower():
        return model.transformer.h
    elif "neox" in str(model.__class__).lower():
        return model.gpt_neox.layers
    else:
        raise NotImplementedError(
            f"Architecture {type(model)} is not supported. "
            "See the upstream llm-awq repo for extending model support."
        )


def move_embed(model: nn.Module, device: str) -> None:
    """Move embedding layers of *model* to *device*."""
    if isinstance(model, LlamaForCausalLM) or (
        Qwen2ForCausalLM is not None and isinstance(model, Qwen2ForCausalLM)
    ):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif isinstance(model, OPTForCausalLM):
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(device)
    elif isinstance(model, BloomForCausalLM):
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
        model.transformer.word_embeddings_layernorm = (
            model.transformer.word_embeddings_layernorm.to(device)
        )
    elif "mpt" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.emb_drop = model.transformer.emb_drop.to(device)
    elif "falcon" in str(model.__class__).lower():
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
    elif "bigcode" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.wpe = model.transformer.wpe.to(device)
        model.transformer.drop = model.transformer.drop.to(device)
    elif "neox" in str(model.__class__).lower():
        model.gpt_neox.embed_in = model.gpt_neox.embed_in.to(device)
        model.gpt_neox.emb_dropout = model.gpt_neox.emb_dropout.to(device)
        model.embed_out = model.embed_out.to(device)
    else:
        raise NotImplementedError(
            f"Architecture {type(model)} is not supported for embedding move."
        )


def get_named_linears(module: nn.Module) -> Dict[str, nn.Linear]:
    """Return a dict of all ``nn.Linear`` sub-modules in *module*."""
    return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}
