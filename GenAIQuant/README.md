# GenAIQuant

[![python](https://img.shields.io/badge/-Python_3.11|3.12|3.13-blue?logo=python&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)


GenAIQuant is a quantization tool designed to optimize Large Language Models (LLMs) and Vision-Language Models (VLMs) for the NXP Ara240 NPU.

### Key Features

- **Outlier Reduction**: QuaRot rotation-based optimization to improve quantization stability
- **Bit Allocation**: ShortGPT-based mixed-precision bit allocation for optimal performance
- **State-of-the-art Quantization Methods**: GPTQ, eQAT (efficient quantization-aware training), and Modality-Balanced Quantization (MBQ).
- **Multi-GPU Support**: Distributed quantization pipeline via `torchrun` for faster processing
- **Flexible Calibration**: Support for custom calibration datasets (text and multimodal)
- **Comprehensive Evaluation**: Built-in benchmarking with lm-evaluation-harness and VLMEvalKit
- **Model Analysis**: Observatory tool for profiling quantization sensitivity and error sources


### Supported Architectures

| Model Family | Architectures | Modality |
|--------------|---------------|----------|
| **Llama2** | [Llama2-7B](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) | Text |
| **Llama3** | [Llama3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Llama3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [Llama3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Text |
| **Qwen2** | [Qwen2-7B](https://huggingface.co/Qwen/Qwen2-7B) | Text |
| **Qwen2.5** | [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Text |
| **Qwen2.5-VL** | [Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)  | Vision-Language |
| **Qwen3** | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Text |
| **Qwen3-VL** | [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)  | Vision-Language |

## Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Installation](#2-installation)
3. [Getting Started with GenAIQuant](#3-getting-started-with-genaiquant)
4. [Examples](#4-examples)
5. [Advanced Features](#5-advanced-features)

## 1. System Requirements

Before installing, ensure your system meets the following requirements:

| Component | Requirement |
|-----------|-------------|
| **Operating System** | Linux-based ecosystem (x86_64 recommended) |
| **Python** | ≥ 3.11 |
| **GLIBC** | ≥ 2.32 |
| **CUDA** | ≥ 12.0 |
| **GPU** | 80GB VRAM recommended |
| **Disk Space** | ≥ 200GB available |

> **Note:** Depending on the quantization flow, small models (1-3B) may work with lower VRAM, but 80GB is recommended for running the higher complexity workflows for larger models (7B+).

## 2. Installation

### Install from source 

For best user experience, we recommend using `uv`:

```bash
# Linux
uv sync --extra fast
source .venv/bin/activate
```

> Note: In case you dont have `uv` installed, please visit https://docs.astral.sh/uv/getting-started/ for instructions on how to install it.

Alternatively, you can install GenAIQuant using pip:

```bash
# Linux
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install ".[fast]" # alternatively use -e to install in editable mode
```

> Notes: 
> - The above installations will install the `fast-hadamard-transform` package for efficiency. One can install without this package by simply removing the `--extra fast` or `[fast]` from the installation commands above.
> - In case of any issues at the time of installing GenAIQuant with `fast-hadamard-transform`, ensure you are using the specified GLIBC version. Alternatively, try cloning fast-hadamard-transform from `https://github.com/Dao-AILab/fast-hadamard-transform.git` and installing from source via `pip install --no-build-isolation .`
> - Python3.11, 3.12 or 3.13 are recommended.


### Install using the GenAIQuant SDK Wheel

Alternatively, one can install GenAIQuant using the pre-built wheel package.

Using `uv`:

```bash
uv venv # use --python to request a specific version (e.g., uv venv --python 3.11)
uv pip install "<SDK_ROOT_PATH>/GenAIQuant/release_whl_package/genaiquant-<version>-py3-none-any.whl[fast]"
```

or via `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install "<SDK_ROOT_PATH>/GenAIQuant/release_whl_package/genaiquant-<version>-py3-none-any.whl[fast]"
```

## 3. Getting Started with GenAIQuant

GenAIQuant applies optimization techniques, such as outlier reduction (e.g., QuaRot) and quantization (GPTQ, eQAT, etc.), to improve model efficiency. It then exports the optimized model in a dequantized format, ready for compilation using the Ara2 GenAI Compiler.

Using GenAIQuant is straightforward. Users simply provide a Hugging Face model along with configuration files that define the quantization and optimization pipeline.

### General Command

```bash
python -m GenAIQuant --model <MODEL_NAME> --config <CONFIG_PATH> [OPTIONS]
```

### Required Arguments

- `--model MODEL`: Path to local model or Hugging Face model name
- `--config CONFIG`: Path to configuration file defining the optimization pipeline (`.yaml`)

### Optional Arguments

- `--evaluate-fp`: Evaluate model without quantization. This can be useful for quantifying baseline floating point performance (default: `False`)
- `--skip-evaluation`: Skip QDQ and evaluation flow (default: `False`)
- `--skip-quantization`: Skip optimization pipeline, run evaluation only (default: `False`)

- `--dequantized-model-path`: Reuse an existing dequantized model for evaluation. Accepts either a prior GenAIQuant run directory or its `dequant` subdirectory. When supplied, the quantization pipeline is skipped automatically.

For evaluation-only runs:

- `--skip-quantization` and `--dequantized-model-path <PATH>` are functionally equivalent when they resolve to the same dequantized artifact directory.
- `--skip-quantization` uses the path already present in the config. If no path is configured, GenAIQuant falls back to `<output_dir>/dequant`.
- `--dequantized-model-path` is the explicit form and overrides the config value for that run.
- Setting `evaluation.dequantized_model_path` in the config is equivalent to passing `--dequantized-model-path <PATH>` on the CLI, as long as both resolve to the same directory.
- If either `evaluation.dequantized_model_path` or `--dequantized-model-path <PATH>` is provided, you do not need to also pass `--skip-quantization`.

### Multi-GPU Quantization (torchrun)

GenAIQuant supports multi-GPU execution for the quantization pipeline. Launch with `torchrun` to shard calibration/optimization work across GPUs.

```bash
# Use 4 GPUs for quantization
torchrun --nproc-per-node=4 -m GenAIQuant --model <MODEL_NAME> --config <CONFIG_PATH>
```

> Note: configure n-proc-per-node to the number of GPUs you'd like to use for optimization

## 4. Examples

We provide various examples for some of the supported architectures:

- [Llama3.1-8B](examples/Llama3.1-8B/README.md)
- [Llama3.2-3B](examples/Llama3.2-3B/README.md)
- [Qwen2.5-VL-3B](examples/Qwen2.5-VL-3B/README.md)
- [Qwen3-VL-4B](examples/Qwen3-VL-4B/README.md)

## 5. Advanced Features

GenAIQuant provides various advanced capabilities for users who need fine-grained control over the quantization pipeline.

The following features are available for advanced use cases:
| Feature | Description | Documentation |
|---------|-------------|---------------|
| **Customizing Configuration Files** | Create and customize configuration files to define your quantization pipeline | [Configuration Guide](docs/customizing_config_files.md) |
| **Observatory (Model Analysis)** | Perform a comprehensive model profiling to facilitate identifying sources of quantization error | [Observatory Documentation](docs/observatory.md) |
| **Custom Calibration Data** | Load your own calibration datasets for LLM and VLM quantization | [Custom Calibration Data Guide](docs/custom_calibration_data.md) |
| **Local Model Loading** | Load (custom) models directly from local storage instead of HuggingFace Hub | [Local Model Loading Guide](docs/loading_custom_local_models.md) |



For simple quantization workflows, these advanced features are optional. Refer to the linked documentation for detailed configuration examples and requirements.
