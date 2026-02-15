"""Calibration dataset loader for AWQ quantization.

Downloads a small validation split from the Pile dataset and tokenises it into
fixed-length blocks that are later fed through the model to collect activation
statistics.

Reference: awq/utils/calib_data.py in the upstream llm-awq repository.
"""

import logging
from typing import List

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# Default HuggingFace dataset used for calibration.
_DEFAULT_DATASET = "mit-han-lab/pile-val-backup"


def get_calib_dataset(
    tokenizer: PreTrainedTokenizer,
    dataset_name: str = "pileval",
    n_samples: int = 128,
    block_size: int = 512,
    seed: int = 42,
) -> List[torch.Tensor]:
    """Load and tokenise a calibration dataset into fixed-length blocks.

    Args:
        tokenizer: HuggingFace tokenizer used to encode text samples.
        dataset_name: Currently only ``"pileval"`` is supported.
        n_samples: Number of raw text samples to collect before
            concatenation.
        block_size: Token-level block size for the resulting tensors.
        seed: Random seed for shuffling the dataset.

    Returns:
        A list of ``torch.Tensor`` blocks, each of shape ``[1, block_size]``.
    """
    if dataset_name != "pileval":
        raise ValueError(
            f"Unsupported calibration dataset: {dataset_name!r}. "
            "Only 'pileval' is currently supported."
        )

    logger.info("Loading calibration dataset from %s ...", _DEFAULT_DATASET)
    dataset = load_dataset(_DEFAULT_DATASET, split="validation")
    dataset = dataset.shuffle(seed=seed)

    samples: List[torch.Tensor] = []
    n_collected = 0
    for record in dataset:
        line = record["text"].strip()
        encoded = tokenizer.encode(line)
        if len(encoded) > 512:
            continue
        sample = torch.tensor([encoded])
        if sample.numel() == 0:
            continue
        samples.append(sample)
        n_collected += 1
        if n_collected == n_samples:
            break

    cat_samples = torch.cat(samples, dim=1)
    n_blocks = cat_samples.shape[1] // block_size
    logger.info("Split calibration data into %d blocks of %d tokens", n_blocks, block_size)

    return [
        cat_samples[:, i * block_size : (i + 1) * block_size]
        for i in range(n_blocks)
    ]
