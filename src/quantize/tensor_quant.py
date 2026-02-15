"""Low-level tensor quantization primitives.

Implements pseudo (simulated) quantization at the tensor level.  These
functions are used both during the AWQ scale/clip search and during the
final model quantization step.

Reference: awq/quantize/quantizer.py (pseudo_quantize_tensor) in llm-awq.
"""

from typing import Optional, Tuple, Union

import torch


def pseudo_quantize_tensor(
    w: torch.Tensor,
    n_bit: int = 4,
    zero_point: bool = True,
    q_group_size: int = -1,
    inplace: bool = False,
    get_scale_zp: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Simulate quantization by rounding weights and rescaling back to FP.

    Args:
        w: Weight tensor of shape ``[out_features, in_features]``.
        n_bit: Quantization bit-width (e.g. 4).
        zero_point: If ``True``, use asymmetric (min/max) quantization.
        q_group_size: Group size for group-wise quantization.  ``-1`` means
            per-row quantization.
        inplace: Modify ``w`` in-place to save memory.
        get_scale_zp: If ``True``, also return the computed scales and
            zero-points.

    Returns:
        The pseudo-quantized tensor (same shape as ``w``).  If
        *get_scale_zp* is ``True``, returns a tuple of
        ``(quantized_w, scales, zeros)``.
    """
    org_w_shape = w.shape
    if q_group_size > 0:
        assert org_w_shape[-1] % q_group_size == 0
        w = w.reshape(-1, q_group_size)
    assert w.dim() == 2

    if zero_point:
        max_val = w.amax(dim=1, keepdim=True)
        min_val = w.amin(dim=1, keepdim=True)
        max_int = 2**n_bit - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
    else:
        max_val = w.abs().amax(dim=1, keepdim=True)
        max_val = max_val.clamp(min=1e-5)
        max_int = 2 ** (n_bit - 1) - 1
        min_int = -(2 ** (n_bit - 1))
        scales = max_val / max_int
        zeros = torch.zeros_like(scales)

    assert torch.isnan(scales).sum() == 0
    assert torch.isnan(w).sum() == 0

    if inplace:
        ((w.div_(scales).round_().add_(zeros)).clamp_(min_int, max_int).sub_(zeros)).mul_(
            scales
        )
    else:
        w = (torch.clamp(torch.round(w / scales) + zeros, min_int, max_int) - zeros) * scales

    assert torch.isnan(w).sum() == 0
    w = w.reshape(org_w_shape)

    if get_scale_zp:
        return w, scales.view(w.shape[0], -1), zeros.view(w.shape[0], -1)
    return w
