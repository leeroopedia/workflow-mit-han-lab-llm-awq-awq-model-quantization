#!/usr/bin/env python3
"""Load pre-computed AWQ results, quantize, and save a checkpoint.

This script is a convenience wrapper for the common case where AWQ
search results already exist (either computed locally or downloaded
from the AWQ Model Zoo) and you want to produce a quantized checkpoint.

Usage:
    python scripts/apply_and_save.py \\
        --model_path meta-llama/Llama-2-7b-hf \\
        --awq_results ./awq_cache/llama-2-7b-w4-g128.pt \\
        --output ./quant_cache/llama-2-7b-w4-g128.pt \\
        --w_bit 4 --q_group_size 128
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.quantize.apply import apply_awq
from src.quantize.quantizer import real_quantize_model_weight

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True, help="HuggingFace model path")
    parser.add_argument("--awq_results", type=str, required=True, help="Path to AWQ search results (.pt)")
    parser.add_argument("--output", type=str, required=True, help="Output path for quantized checkpoint")
    parser.add_argument("--w_bit", type=int, default=4, help="Quantization bit-width (default: 4)")
    parser.add_argument("--q_group_size", type=int, default=128, help="Group size (default: 128)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    q_config = {"zero_point": True, "q_group_size": args.q_group_size}
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    logger.info("Loading model from %s ...", args.model_path)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.use_cache = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, config=config, trust_remote_code=True,
        torch_dtype=torch_dtype, low_cpu_mem_usage=True,
    )
    model.eval()

    logger.info("Loading AWQ results from %s ...", args.awq_results)
    awq_results = torch.load(args.awq_results, map_location="cpu")
    apply_awq(model, awq_results)

    logger.info("Quantizing weights (w_bit=%d, group_size=%d)...", args.w_bit, args.q_group_size)
    real_quantize_model_weight(model, w_bit=args.w_bit, q_config=q_config)

    output_path = args.output
    if not output_path.endswith("v2.pt"):
        output_path = output_path.replace(".pt", "-v2.pt")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    logger.info("Saving quantized checkpoint to %s ...", output_path)
    torch.save(model.cpu().state_dict(), output_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()
