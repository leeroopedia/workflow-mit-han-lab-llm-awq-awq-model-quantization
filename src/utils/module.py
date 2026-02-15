"""Utilities for looking up and modifying named sub-modules.

Reference: awq/utils/module.py in the upstream llm-awq repository.
"""

from typing import List, Tuple, Union

import torch.nn as nn

__all__ = [
    "get_op_by_name",
    "set_op_by_name",
    "get_op_name",
    "append_str_prefix",
]


def get_op_by_name(module: nn.Module, op_name: str) -> nn.Module:
    """Retrieve a sub-module by its dotted name relative to *module*."""
    for name, m in module.named_modules():
        if name == op_name:
            return m
    raise ValueError(f"Cannot find op {op_name!r} in module {module}")


def set_op_by_name(layer: nn.Module, name: str, new_module: nn.Module) -> None:
    """Replace the sub-module at *name* (dotted path) inside *layer*."""
    levels = name.split(".")
    if len(levels) > 1:
        mod_ = layer
        for part in levels[:-1]:
            mod_ = mod_[int(part)] if part.isdigit() else getattr(mod_, part)
        setattr(mod_, levels[-1], new_module)
    else:
        setattr(layer, name, new_module)


def get_op_name(module: nn.Module, op: nn.Module) -> str:
    """Get the dotted name of *op* relative to *module*."""
    for name, m in module.named_modules():
        if m is op:
            return name
    raise ValueError(f"Cannot find op {op} in module {module}")


def append_str_prefix(
    x: Union[str, tuple, list, object],
    prefix: str,
) -> Union[str, tuple, list, object]:
    """Recursively prepend *prefix* to all string elements in a nested structure."""
    if isinstance(x, str):
        return prefix + x
    elif isinstance(x, tuple):
        return tuple(append_str_prefix(y, prefix) for y in x)
    elif isinstance(x, list):
        return [append_str_prefix(y, prefix) for y in x]
    return x
