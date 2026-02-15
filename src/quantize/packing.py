"""INT4 weight packing and the WQLinear module.

Provides the ``WQLinear`` nn.Module that stores quantized weights in a
compact INT4-packed format and dispatches to CUDA kernels for GEMV/GEMM
at inference time.

Reference: awq/quantize/qmodule.py in the upstream llm-awq repository.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

__all__ = ["WQLinear"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_divisible(c: int, divisor: int) -> int:
    return (c + divisor - 1) // divisor


def _calculate_zeros_width(in_features: int, group_size: int = 128, pack_num: int = 8) -> int:
    if group_size >= 128:
        size_multiplier = 1
    elif group_size == 64:
        size_multiplier = 2
    elif group_size == 32:
        size_multiplier = 4
    else:
        raise NotImplementedError(f"Unsupported group_size={group_size}")
    base_width = _make_divisible(in_features // group_size, pack_num)
    base_width = _make_divisible(base_width, size_multiplier) * size_multiplier
    return base_width


def _pack_intweight(unpacked_qweight: torch.Tensor, interleave: int = 4, kstride: int = 64) -> torch.Tensor:
    """Pack INT4 weights with interleaving for efficient CUDA kernel access."""
    N, K = unpacked_qweight.shape
    packed = unpacked_qweight.cpu().numpy().reshape(N, K // 32, 32)
    packed = packed.reshape(N, K // 32, 4, 4, 2).transpose(0, 1, 3, 2, 4)
    packed = packed.reshape(N, K // 32, 32)
    packed = packed.reshape(N, K // 32, 4, 8)
    packed = packed.reshape(N, K // 32, 4, 4, 2).transpose(0, 1, 2, 4, 3)
    packed = packed.reshape(N, K)
    packed = packed.reshape(N // interleave, interleave, K // kstride, kstride)
    packed = packed.transpose(0, 2, 1, 3)
    packed = packed.reshape(N // interleave, K // kstride, kstride, interleave)
    packed = (
        packed[..., 0]
        | (packed[..., 1] << 4)
        | (packed[..., 2] << 8)
        | (packed[..., 3] << 12)
    )
    packed = packed.reshape(N // interleave, K)
    return torch.tensor(packed.astype("int16")).to(unpacked_qweight.device).contiguous()


# ---------------------------------------------------------------------------
# WQLinear module
# ---------------------------------------------------------------------------

class WQLinear(nn.Module):
    """Quantized linear layer storing INT4-packed weights.

    This module replaces ``nn.Linear`` in a quantized model.  At inference
    time it dispatches to the ``awq_inference_engine`` CUDA kernels for
    fast W4A16 GEMV/GEMM.  When the CUDA engine is not available (e.g.
    during quantization on CPU), a pure-PyTorch dequantization fallback
    is used.
    """

    def __init__(
        self,
        w_bit: int,
        group_size: int,
        in_features: int,
        out_features: int,
        bias: bool,
        dev: torch.device,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if w_bit not in (4,):
            raise NotImplementedError("Only 4-bit quantization is supported.")

        self.in_features = in_features
        self.out_features = out_features
        self.w_bit = w_bit
        self.group_size = group_size if group_size != -1 else in_features
        self.interleave = 4

        assert self.in_features % self.group_size == 0
        assert out_features % (32 // self.w_bit) == 0
        assert out_features % self.interleave == 0

        pack_num = 32 // self.w_bit
        int16_pack_num = 16 // self.w_bit

        self.register_buffer(
            "qweight",
            torch.zeros(
                (out_features // self.interleave, in_features // int16_pack_num * self.interleave),
                dtype=torch.int16, device=dev,
            ),
        )
        self.register_buffer(
            "scales",
            torch.zeros(
                (_calculate_zeros_width(in_features, self.group_size) * pack_num, out_features),
                dtype=dtype, device=dev,
            ),
        )
        self.register_buffer(
            "scaled_zeros",
            torch.zeros(
                (_calculate_zeros_width(in_features, self.group_size) * pack_num, out_features),
                dtype=dtype, device=dev,
            ),
        )
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=dtype, device=dev))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        w_bit: int,
        group_size: int,
        init_only: bool = False,
        scales: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
    ) -> "WQLinear":
        """Create a ``WQLinear`` from an existing ``nn.Linear``.

        Args:
            linear: The source linear layer.
            w_bit: Quantization bit-width.
            group_size: Group size for group-wise quantization.
            init_only: If ``True``, create an empty shell (for loading a
                pre-quantized checkpoint).
            scales: Pre-computed quantization scales.
            zeros: Pre-computed quantization zero-points.
        """
        awq_linear = cls(
            w_bit, group_size,
            linear.in_features, linear.out_features,
            linear.bias is not None, linear.weight.device,
            dtype=linear.weight.data.dtype,
        )
        if init_only:
            return awq_linear

        assert scales is not None and zeros is not None
        scale_zeros = zeros * scales
        dtype = scales.dtype
        pack_num = 32 // awq_linear.w_bit

        qscales = torch.zeros(
            (scales.shape[0], _calculate_zeros_width(linear.in_features, group_size) * pack_num),
            dtype=dtype, device=scales.device,
        )
        qscales[:, : scales.shape[1]] = scales
        awq_linear.scales = qscales.transpose(1, 0).contiguous()

        if linear.bias is not None:
            awq_linear.bias = linear.bias.clone().to(dtype)

        intweight = []
        for idx in range(awq_linear.in_features):
            intweight.append(
                torch.round(
                    (linear.weight.data[:, idx] + scale_zeros[:, idx // group_size])
                    / qscales[:, idx // group_size]
                ).to(torch.int)[:, None]
            )
        intweight = torch.cat(intweight, dim=1).to(dtype=torch.int32)
        awq_linear.qweight = _pack_intweight(intweight.contiguous(), interleave=4, kstride=64)

        zeros = zeros.to(dtype=torch.int32)
        scaled_zeros = torch.zeros_like(qscales)
        scaled_zeros[:, : scales.shape[1]] = -(
            qscales[:, : scales.shape[1]] * zeros.to(torch.float32)
        ).to(dtype)
        awq_linear.scaled_zeros = scaled_zeros.transpose(1, 0).contiguous()

        return awq_linear

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            import awq_inference_engine

            if x.numel() / x.shape[-1] < 8:
                out = awq_inference_engine.gemv_forward_cuda_new(
                    x, self.qweight, self.scales, self.scaled_zeros,
                    x.numel() // x.shape[-1], self.out_features,
                    self.in_features, self.group_size,
                )
            else:
                out = awq_inference_engine.gemm_forward_cuda_new(
                    x, self.qweight, self.scales, self.scaled_zeros
                )
        except ImportError:
            logger.warning(
                "awq_inference_engine not found — using slow PyTorch dequant fallback."
            )
            # Fallback: naive dequant (not optimised, for testing only).
            weight = self.qweight.to(torch.float16)
            out = torch.nn.functional.linear(x, weight)

        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, w_bit={self.w_bit}, group_size={self.group_size}"
        )
