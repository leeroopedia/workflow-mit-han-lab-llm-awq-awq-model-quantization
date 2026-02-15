#!/usr/bin/env python3
"""Quantize a HuggingFace LLM to INT4 using AWQ.

This is the main entry point for the AWQ Model Quantization workflow.
It orchestrates the full pipeline: calibration data preparation, AWQ
scale/clip search, weight quantization, and checkpoint saving.

Usage:
    # Step 1: Run AWQ search and save results
    python scripts/quantize.py \\
        --model_path meta-llama/Llama-2-7b-hf \\
        --w_bit 4 --q_group_size 128 \\
        --run_awq --dump_awq ./awq_cache/llama-2-7b-w4-g128.pt

    # Step 2: Load AWQ results and produce quantized checkpoint
    python scripts/quantize.py \\
        --model_path meta-llama/Llama-2-7b-hf \\
        --w_bit 4 --q_group_size 128 \\
        --load_awq ./awq_cache/llama-2-7b-w4-g128.pt \\
        --q_backend real \\
        --dump_quant ./quant_cache/llama-2-7b-w4-g128.pt

    # Or do it all in one shot:
    python scripts/quantize.py \\
        --model_path meta-llama/Llama-2-7b-hf \\
        --w_bit 4 --q_group_size 128 \\
        --run_awq \\
        --dump_awq ./awq_cache/llama-2-7b-w4-g128.pt
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Allow importing from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.quantize.search import run_awq
from src.quantize.apply import apply_awq
from src.quantize.quantizer import pseudo_quantize_model_weight, real_quantize_model_weight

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
    # Model
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="HuggingFace model path or local directory",
    )
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
        help="Model precision for loading (default: float16)",
    )

    # Quantization config
    parser.add_argument("--w_bit", type=int, default=4, help="Quantization bit-width (default: 4)")
    parser.add_argument(
        "--q_group_size", type=int, default=128,
        help="Group size for group-wise quantization (default: 128, -1 for per-row)",
    )
    parser.add_argument(
        "--no_zero_point", action="store_true",
        help="Disable asymmetric (zero-point) quantization",
    )
    parser.add_argument(
        "--q_backend", type=str, default="real", choices=["fake", "real"],
        help="Quantization backend: 'fake' (pseudo) or 'real' (packed INT4) (default: real)",
    )

    # AWQ search
    parser.add_argument("--run_awq", action="store_true", help="Run the AWQ search process")
    parser.add_argument("--dump_awq", type=str, default=None, help="Save AWQ search results to this path")
    parser.add_argument("--load_awq", type=str, default=None, help="Load AWQ search results from this path")

    # Calibration
    parser.add_argument("--n_samples", type=int, default=128, help="Number of calibration samples (default: 128)")
    parser.add_argument("--seqlen", type=int, default=512, help="Calibration sequence length (default: 512)")

    # Output
    parser.add_argument("--dump_quant", type=str, default=None, help="Save quantized checkpoint to this path")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    q_config = {
        "zero_point": not args.no_zero_point,
        "q_group_size": args.q_group_size,
    }
    logger.info("Quantization config: %s", q_config)

    # --- Load model and tokenizer ---
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    logger.info("Loading model from %s (dtype=%s)...", args.model_path, args.dtype)

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, use_fast=False, trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, config=config, trust_remote_code=True,
        torch_dtype=torch_dtype, low_cpu_mem_usage=True,
    )
    model.eval()

    # --- Step 1: AWQ search ---
    if args.run_awq:
        logger.info("Running AWQ scale and clip search (w_bit=%d)...", args.w_bit)
        awq_results = run_awq(
            model, tokenizer,
            w_bit=args.w_bit,
            q_config=q_config,
            n_samples=args.n_samples,
            seqlen=args.seqlen,
        )
        if args.dump_awq:
            os.makedirs(os.path.dirname(args.dump_awq) or ".", exist_ok=True)
            torch.save(awq_results, args.dump_awq)
            logger.info("AWQ search results saved to %s", args.dump_awq)

        if not args.dump_quant:
            logger.info("AWQ search complete. Use --dump_quant to also produce a quantized checkpoint.")
            return

    # --- Step 2: Apply AWQ transforms ---
    if args.load_awq:
        logger.info("Loading AWQ results from %s ...", args.load_awq)
        awq_results = torch.load(args.load_awq, map_location="cpu")
        apply_awq(model, awq_results)
    elif args.run_awq:
        # Already applied during the search
        apply_awq(model, awq_results)

    # --- Step 3: Quantize weights ---
    if args.q_backend == "fake":
        logger.info("Applying pseudo (fake) quantization...")
        pseudo_quantize_model_weight(model, w_bit=args.w_bit, q_config=q_config)
    elif args.q_backend == "real":
        logger.info("Applying real INT4 quantization and packing...")
        real_quantize_model_weight(model, w_bit=args.w_bit, q_config=q_config)

    # --- Step 4: Save checkpoint ---
    if args.dump_quant:
        if not args.dump_quant.endswith("v2.pt"):
            args.dump_quant = args.dump_quant.replace(".pt", "-v2.pt")
            logger.info("Auto-renamed output to v2 format: %s", args.dump_quant)
        os.makedirs(os.path.dirname(args.dump_quant) or ".", exist_ok=True)
        logger.info("Saving quantized checkpoint to %s ...", args.dump_quant)
        torch.save(model.cpu().state_dict(), args.dump_quant)
        logger.info("Quantized checkpoint saved successfully.")


if __name__ == "__main__":
    main()
