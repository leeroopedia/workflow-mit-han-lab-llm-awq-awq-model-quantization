# AWQ Model Quantization

> Compress large language model weights from FP16 to INT4 using Activation-aware Weight Quantization, reducing memory footprint by ~4x while preserving accuracy.

## Overview

### What is this?

AWQ (Activation-aware Weight Quantization) is a technique for compressing LLM weights from 16-bit floating point down to 4-bit integers. Instead of treating all weights equally, AWQ identifies the most important weight channels by looking at activation patterns and protects them during quantization. The result is a model that uses roughly 4x less memory with minimal accuracy loss.

### Why use this?

Running large language models requires significant GPU memory — a 7B-parameter model needs ~14 GB in FP16, while a 70B model needs ~140 GB. AWQ quantization reduces these requirements to ~3.5 GB and ~35 GB respectively, making it possible to run large models on consumer GPUs or deploy them more cost-effectively in production. Unlike naive quantization approaches, AWQ preserves model quality by focusing its precision budget on the channels that matter most.

### When to use this?

Use this workflow when you have a pretrained LLM in HuggingFace format and need to:

- Deploy it on hardware with limited GPU memory (e.g. a single RTX 3090/4090)
- Reduce inference serving costs by fitting more models per GPU
- Run models on edge devices (e.g. NVIDIA Jetson Orin)

**Example use cases:**

- Quantize Llama-2-7B from ~14 GB to ~3.5 GB for single-GPU deployment
- Compress Llama-2-70B to fit on 2x A100-40GB instead of 4x
- Prepare a model for fast inference with [TinyChat](https://github.com/mit-han-lab/llm-awq/tree/main/tinychat)

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ with CUDA support
- A CUDA-capable GPU (required for the AWQ search and quantization)
- ~2x the model size in CPU RAM (for loading the FP16 model)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mit-han-lab-llm-awq-awq-model-quantization.git
cd workflow-mit-han-lab-llm-awq-awq-model-quantization
pip install -r requirements.txt
```

### Basic Usage

**One-shot quantization** (AWQ search + quantize + save):

```bash
# Step 1: Run AWQ search
python scripts/quantize.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --w_bit 4 --q_group_size 128 \
    --run_awq \
    --dump_awq ./awq_cache/llama-2-7b-w4-g128.pt

# Step 2: Apply AWQ results and produce quantized checkpoint
python scripts/quantize.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --w_bit 4 --q_group_size 128 \
    --load_awq ./awq_cache/llama-2-7b-w4-g128.pt \
    --q_backend real \
    --dump_quant ./quant_cache/llama-2-7b-w4-g128.pt
```

**Using pre-computed AWQ results** (from the [AWQ Model Zoo](https://huggingface.co/datasets/mit-han-lab/awq-model-zoo)):

```bash
python scripts/apply_and_save.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --awq_results ./awq_cache/llama-2-7b-w4-g128.pt \
    --output ./quant_cache/llama-2-7b-w4-g128.pt
```

---

## Project Structure

```
workflow-mit-han-lab-llm-awq-awq-model-quantization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                # Default quantization parameters
├── scripts/
│   ├── quantize.py                 # Main entry point (search + quantize)
│   └── apply_and_save.py           # Apply pre-computed AWQ results
└── src/
    ├── __init__.py
    ├── data/
    │   ├── __init__.py
    │   └── calibration.py          # Calibration dataset loader
    ├── quantize/
    │   ├── __init__.py
    │   ├── search.py               # AWQ search orchestrator (run_awq)
    │   ├── apply.py                # Apply AWQ results (apply_awq)
    │   ├── auto_scale.py           # Activation-aware scaling search
    │   ├── auto_clip.py            # Weight clipping via MSE minimization
    │   ├── tensor_quant.py         # Low-level tensor quantization
    │   ├── quantizer.py            # Model-level quantization (pseudo/real)
    │   └── packing.py              # INT4 weight packing (WQLinear)
    └── utils/
        ├── __init__.py
        ├── module.py               # Module name/traversal utilities
        └── model_layers.py         # Model-specific layer accessors
```

**Why this structure?** The workflow naturally separates into three concerns: (1) data preparation for calibration, (2) the multi-step quantization pipeline, and (3) model-agnostic utilities. The `scripts/` directory provides clear entry points, while `config/` holds reproducible parameter sets. This mirrors standard ML project conventions and makes it straightforward to add new model architectures or quantization strategies.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | HuggingFace model ID or local path | (required) |
| `--w_bit` | Quantization bit-width | `4` |
| `--q_group_size` | Weights per quantization group | `128` |
| `--no_zero_point` | Disable asymmetric quantization | `False` |
| `--q_backend` | `"real"` (packed INT4) or `"fake"` (simulated) | `"real"` |
| `--n_samples` | Number of calibration samples | `128` |
| `--seqlen` | Calibration token block length | `512` |
| `--dtype` | Model loading precision | `"float16"` |

Default values are also stored in `config/default.yaml` for reference.

---

## Detailed Usage

### Step-by-Step Guide

The AWQ quantization workflow consists of six steps:

#### 1. Environment Setup

Install dependencies. A CUDA toolkit and GPU are required for the quantization kernels.

```bash
pip install -r requirements.txt
```

#### 2. Calibration Data Preparation

The workflow automatically downloads the [Pile validation set](https://huggingface.co/datasets/mit-han-lab/pile-val-backup) and tokenizes it into fixed-length blocks. This is handled internally — no manual data download is needed.

- Default: 128 samples, 512-token blocks
- Override with `--n_samples` and `--seqlen`

#### 3. AWQ Scale and Clip Search

For each transformer layer, the search algorithm:
- Hooks into linear layers to capture activation magnitudes
- Performs a grid search over per-channel scaling ratios (20 grid points)
- Optimizes weight clipping ranges via MSE minimization

```bash
python scripts/quantize.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --w_bit 4 --q_group_size 128 \
    --run_awq --dump_awq ./awq_cache/results.pt
```

This step is compute-intensive but only needs to run once per model. Pre-computed results for popular models are available at the [AWQ Model Zoo](https://huggingface.co/datasets/mit-han-lab/awq-model-zoo).

#### 4. Apply AWQ Transforms

Load saved search results and apply the optimal scales and clips to the FP16 weights:

```bash
python scripts/quantize.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --load_awq ./awq_cache/results.pt \
    ...
```

#### 5. Weight Quantization and Packing

Quantize the transformed weights to INT4 and pack them into the `WQLinear` module format:

- **Real quantization** (`--q_backend real`): Produces packed INT4 weights for deployment
- **Pseudo quantization** (`--q_backend fake`): Simulates quantization noise in FP16 (for evaluation)

#### 6. Save Quantized Checkpoint

The quantized state dict is saved as a `.pt` file (auto-renamed to `*-v2.pt`):

```bash
python scripts/quantize.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --w_bit 4 --q_group_size 128 \
    --load_awq ./awq_cache/results.pt \
    --q_backend real \
    --dump_quant ./quant_cache/llama-2-7b-w4-g128.pt
```

### Supported Models

LLaMA 1/2/3, Qwen 2/2.5, OPT, Bloom, MPT, Falcon, CodeLlama, StarCoder, Vicuna, DeepSeek-R1, and more. See the upstream [llm-awq](https://github.com/mit-han-lab/llm-awq) repository for the full list.

---

## References

- **Paper:** [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- **Source repository:** [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq)
- **Pre-computed AWQ results:** [AWQ Model Zoo on HuggingFace](https://huggingface.co/datasets/mit-han-lab/awq-model-zoo)

---

## License

This workflow implementation follows the structure and algorithms of the [llm-awq](https://github.com/mit-han-lab/llm-awq) project, which is released under the MIT License.
