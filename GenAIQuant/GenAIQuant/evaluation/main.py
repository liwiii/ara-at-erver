# Copyright 2025-2026 NXP
#
# License: LA_OPT_Online Code Hosting NXP_Software_License
# See the LICENSE for more details.
#
# NXP Proprietary. This software is owned or controlled by NXP and may only be used strictly
# in accordance with the applicable license terms. By expressly accepting
# such terms or by downloading, installing, activating and/or otherwise using
# the software, you are agreeing that you have read, and that you agree to
# comply with and are bound by, such license terms. If you do not agree to be
# bound by the applicable license terms, then you may not retain, install,
# activate or otherwise use the software.

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

from GenAIQuant.algorithms.outlier_reduction.rotaters import (
    DownProjHook,
    OfflineRotation,
    OutProjHook,
)
from GenAIQuant.config import Config, PipelineModules
from GenAIQuant.interfaces.base import RotationMatrices
from GenAIQuant.logger import logger
from GenAIQuant.model_preparer.model_name_mapping import SUPPORTED_ARCHITECTURES
from GenAIQuant.model_preparer.utils import ModelType
from GenAIQuant.utils import get_nested_attr, print_config
from GenAIQuant.utils.constants import (
    BIT_ALLOCATION_FILENAME,
    DEQUANT_EVALUATION_DIR,
    DEQUANT_OUTPUT_DIR,
    FLOAT_EVALUALTION_DIR,
    ROTATION_MATRICE_FILENAME,
)
from GenAIQuant.utils.distributed import (
    enable_distributed,
    get_local_rank,
    init_distributed_if_needed,
    is_distributed,
)

from .evaluator import Evaluator
from .models import QDQ_MODEL_TYPE_MAPPING
from .qdq import add_qdq_hooks, quantize_weights

if TYPE_CHECKING:
    from transformers.modeling_utils import PreTrainedModel

    from GenAIQuant.config.algorithm_configs import OutlierReductionConfig
    from GenAIQuant.model_preparer.metas.meta import ArchitectureMeta


def register_rotation_hooks(
    model: PreTrainedModel,
    meta: ArchitectureMeta,
    config: OutlierReductionConfig,
    rotation_matrices: RotationMatrices,
):
    hook_handlers = []

    if not config.online:
        return hook_handlers

    rotate_output_layers = meta.online_rotations["rotate_output"]
    counter = 0

    hidden_size = model.config.text_config.hidden_size
    num_attention_heads = model.config.text_config.num_attention_heads

    for name, module in model.named_modules():
        assert meta.vision_model_name is not None
        if meta.vision_model_name in name:
            logger.debug("No online rotations on vision section of model")
            continue

        split = ".".join(name.rsplit(".", 2)[-2:])

        if split in rotate_output_layers:
            parent_module_name = ".".join(name.split(".")[:-1])
            curr_module_name = name.split(".")[-1]
            parent_module = get_nested_attr(model, parent_module_name)

            if counter % 2 == 0:
                setattr(
                    parent_module,
                    curr_module_name,
                    OutProjHook(module, hidden_size, num_attention_heads),
                )
            else:
                setattr(
                    parent_module,
                    curr_module_name,
                    DownProjHook(
                        module,
                        model.config.text_config.intermediate_size,
                    ),
                )
            counter += 1

    return hook_handlers


@torch.no_grad
def quantize_model(
    model: PreTrainedModel,
    config: Config,
    rotation_matrices: RotationMatrices | None,
    bit_allocation: dict[str, int] | None,
):
    model_type = model.config.model_type
    meta = SUPPORTED_ARCHITECTURES.get(model_type, None)

    hook_handlers = []

    if meta is None:
        raise NotImplementedError(f"model: `{model_type}` not currently supported")

    if PipelineModules.OUTLIER_REDUCTION in config.quantization.pipeline:
        if rotation_matrices is None:
            raise ValueError(
                "Expected rotation matrices to not be None since outlier_reduction"
                " is in Config"
            )

        hook_handlers += register_rotation_hooks(
            model, meta, config.quantization.outlier_reduction, rotation_matrices
        )

    assert config.evaluation is not None, (
        "Evaluation Config should be set to be in this function"
    )

    if config.evaluation.weight_only or config.evaluation.no_quantization:
        logger.info("Activation quantization is disabled")
    else:
        print_config(config.a_qconfig, "Activation Q_Config")
        quantizers, hook_handlers = add_qdq_hooks(model, meta, config.a_qconfig)

    print_config(config.w_qconfig, "Weight Q_Config")
    if config.evaluation.no_quantization:
        logger.info("Weight quantization is disabled")
    else:
        logger.info("Quantizing models weights")
        quantize_weights(model, meta, config.w_qconfig, bit_allocation=bit_allocation)

    torch.cuda.empty_cache()

    return model, hook_handlers


def _resolve_eval_device_map(config: Config):
    assert config.evaluation is not None

    device_map = config.evaluation.device_map
    enable_distributed()
    init_distributed_if_needed()
    if not is_distributed():
        return device_map

    # Pin each rank to its own GPU when using torchrun.
    local_rank = get_local_rank()
    if isinstance(device_map, str) and device_map in ("auto", "cuda", "cuda:0"):
        return f"cuda:{local_rank}"

    return device_map


def _resolve_rotated_eval_device_map(config: Config):
    """
    Rotation-aware evaluation mutates modules after `from_pretrained`.

    Auto-sharded multi-GPU device maps are unsafe in that case because the new
    wrapper modules are created after dispatch. Keep rotated evaluation on a
    single device per process unless the caller already supplied an explicit
    device target.
    """
    device_map = _resolve_eval_device_map(config)

    if not torch.cuda.is_available():
        return device_map

    if (
        not isinstance(device_map, str)
        or device_map not in ("auto", "cuda")
    ):
        return device_map

    if is_distributed():
        return f"cuda:{get_local_rank()}"

    if torch.cuda.device_count() <= 1:
        return device_map

    try:
        current_device = torch.cuda.current_device()
    except RuntimeError:
        current_device = 0

    resolved_device = f"cuda:{current_device}"
    logger.info(
        "Using %s for rotated evaluation because rotation hooks are registered "
        "after model load and are not safe with auto-sharded multi-GPU device_map.",
        resolved_device,
    )
    return resolved_device


def _load_tokenizer_or_processor(meta: ArchitectureMeta, model_id: str | Path):
    if meta.model_type == ModelType.VLM:
        processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
        return None, processor

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return tokenizer, None


def _resolve_optional_artifact_path(file_name: str, candidate_dirs: list[Path]):
    for candidate_dir in candidate_dirs:
        candidate_path = candidate_dir / file_name
        if candidate_path.exists():
            return candidate_path

    return candidate_dirs[0] / file_name


def _resolve_dequantized_artifact_paths(config: Config) -> tuple[Path, Path, Path]:
    assert config.evaluation is not None

    output_dir = config.output_dir
    model_path = output_dir / DEQUANT_OUTPUT_DIR
    candidate_dirs = [output_dir]

    external_path = config.evaluation.dequantized_model_path
    if external_path is None:
        return (
            model_path,
            output_dir / BIT_ALLOCATION_FILENAME,
            output_dir / ROTATION_MATRICE_FILENAME,
        )

    if not external_path.exists():
        raise FileNotFoundError(
            "External dequantized model path does not exist: "
            f"{external_path.as_posix()}"
        )

    if not external_path.is_dir():
        raise FileNotFoundError(
            "External dequantized model path must be a directory: "
            f"{external_path.as_posix()}"
        )

    dequant_subdir = external_path / DEQUANT_OUTPUT_DIR
    if dequant_subdir.is_dir():
        model_path = dequant_subdir
        candidate_dirs = [external_path, dequant_subdir]
        logger.info(
            "Using external dequantized model from prior run output at "
            f"{external_path.as_posix()}"
        )
    else:
        model_path = external_path
        candidate_dirs = [external_path, external_path.parent]
        logger.info(
            "Using external dequantized model directory at "
            f"{external_path.as_posix()}"
        )

    return (
        model_path,
        _resolve_optional_artifact_path(BIT_ALLOCATION_FILENAME, candidate_dirs),
        _resolve_optional_artifact_path(ROTATION_MATRICE_FILENAME, candidate_dirs),
    )


def evaluate_full_precision_model(model_id: str, config: Config):
    assert config.evaluation is not None

    device_map = _resolve_eval_device_map(config)
    model_config = AutoConfig.from_pretrained(model_id)
    meta = SUPPORTED_ARCHITECTURES.get(model_config.model_type, None)

    if meta is None:
        raise NotImplementedError(
            f"model type {model_config.model_type} not currently supported"
        )

    model_class = meta.architecture_class

    model = model_class.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=model_config.torch_dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )

    tokenizer, processor = _load_tokenizer_or_processor(meta, model_id)

    eval_dir = config.output_dir / FLOAT_EVALUALTION_DIR

    evaluator = Evaluator.build_from_config(config)
    evaluator.evaluate(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        output_dir=eval_dir,
    )


def run_qdq_and_evaluate(model_id: str, config: Config):
    """
    Load a dequantized model, apply QDQ (Quantize-Dequantize) transformations,
    and evaluate its performance.

    This function performs the following steps:
    1. Loads a dequantized model from the configured output directory or an
       externally supplied path
    2. Optionally loads rotation matrices and bit allocation configurations
    3. Applies quantization to the model using the loaded configurations
    4. Sets up the appropriate tokenizer or processor based on model type
       (VLM or standard LLM)
    5. Evaluates the quantized model using the configured evaluation tasks

    Args:
        model_id (str):
            The Hugging Face model identifier used to load the tokenizer/processor.
            This should match the original model before quantization.

        config (Config):
            Configuration object containing:
                - output_dir: Directory where evaluation outputs are written and,
                    by default, where dequantized model artifacts are read from
                - evaluation: Evaluation configuration including device_map
                    and tasks, optionally including an external dequantized
                    model path
                - Other quantization-related settings

    Returns:
        model:
            The quantized model after evaluation. The model is in evaluation mode
            and loaded on the device(s) specified in config.evaluation.device_map.

    Raises:
        AssertionError: If config.evaluation is None
        NotImplementedError: If the model architecture is not supported or if the model
                           type doesn't have a corresponding QDQ model class
        FileNotFoundError: If the dequantized model path doesn't exist

    Side Effects:
        - Creates a 'dequant_eval' subdirectory in the output directory
        - Writes evaluation results to the dequant_eval directory
        - Loads model weights into GPU/CPU memory based on device_map configuration

    Note:
        - By default, the function expects a 'dequant' subdirectory in
          config.output_dir containing the pretrained model files
        - When evaluation.dequantized_model_path is provided, the model is loaded
          from that external location instead
        - Optional files 'bit_allocation.json' and 'rotation_matrices.pt' will be
          loaded from the resolved artifact directory when present
        - For VLM (Vision-Language Models), a processor is used instead of a tokenizer
    """

    assert config.evaluation is not None

    output_dir = config.output_dir

    model_path, bit_allocation_path, rotation_matrices_path = (
        _resolve_dequantized_artifact_paths(config)
    )

    model_config = AutoConfig.from_pretrained(model_path)
    model_type = model_config.model_type

    meta = SUPPORTED_ARCHITECTURES.get(model_config.model_type, None)

    if meta is None:
        raise NotImplementedError(
            f"model type {model_config.model_type} not currently supported"
        )

    model_class = QDQ_MODEL_TYPE_MAPPING.get(model_type, None)

    if model_class is None:
        raise NotImplementedError(f"Model type `{model_type}` not currently supported")

    # Load model and set to eval mode
    needs_single_device_eval = os.path.exists(rotation_matrices_path)
    device_map = (
        _resolve_rotated_eval_device_map(config)
        if needs_single_device_eval
        else _resolve_eval_device_map(config)
    )
    model = model_class.from_pretrained(
        model_path,
        torch_dtype=model_config.torch_dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map=device_map,
    )

    model = model.eval()

    rotation_matrices = None
    bit_allocation: dict[str, int] | None = None

    if os.path.exists(rotation_matrices_path):
        rotation_matrices = RotationMatrices(
            **torch.load(rotation_matrices_path, weights_only=True)
        )
        # The weights_only argument in torch.load() is a security feature that restricts the loading process to only tensors and primitive types, preventing the execution of arbitrary code from a potentially malicious file

    if os.path.exists(bit_allocation_path):
        with open(bit_allocation_path, "r") as f:
            bit_allocation = json.load(f)

    quantize_model(model, config, rotation_matrices, bit_allocation)

    tokenizer, processor = _load_tokenizer_or_processor(meta, model_path)

    eval_dir = output_dir / DEQUANT_EVALUATION_DIR

    evaluator = Evaluator.build_from_config(config)
    evaluator.evaluate(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        output_dir=eval_dir,
    )

    return model
    # call evaluator
