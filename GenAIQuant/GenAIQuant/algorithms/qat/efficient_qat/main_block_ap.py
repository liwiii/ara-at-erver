# Copyright (c) 2025, Kinara, Inc. All rights reserved.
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

import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from GenAIQuant.logger import logger
from GenAIQuant.utils.dataset_utils_vl import get_vl_dataset
from GenAIQuant.utils.distributed import (
    barrier,
    enable_distributed,
    get_local_rank,
    init_distributed_if_needed,
    is_distributed,
    is_main_process,
)

from .block_ap import block_ap
from .datautils_block import get_llm_dataset
from .utils import find_layers

if TYPE_CHECKING:
    from GenAIQuant.config import QatConfig


_RANDOM_SEED = 0


def _sanitize_cache_component(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value)


def main_block(config, interface, tokenizer, processor=None):
    enable_distributed()
    init_distributed_if_needed()
    distributed = is_distributed()
    local_rank = get_local_rank()
    main_process = (not distributed) or is_main_process()
    model = interface.model
    qat_config: QatConfig = config.quantization.qat
    model_id = model.model_id

    is_multimodal = bool(qat_config.multimodal)

    target_dtype = qat_config.target_dtype
    if not isinstance(target_dtype, torch.dtype):
        raise RuntimeError("Target dtype could not be resolved for Efficient QAT.")
    logger.info("Using target dtype %s for Efficient QAT", target_dtype)

    if is_multimodal:
        if processor is None:
            raise ValueError("Processor is required for multimodal calibration.")
        tokenizer_ref = getattr(processor, "tokenizer", None)
    else:
        tokenizer_ref = tokenizer

    pad_token_id = getattr(tokenizer_ref, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer_ref, "pad_token_type_id", 0)
    pad_token_id = pad_token_id if pad_token_id is not None else 0

    layers_name_prefix = model.meta.layers
    bit_config = {}

    if interface.bit_allocation is not None:
        logger.info(
            "Found Bit Allocation Config in `interface`. Using"
            " `interface.bit_allocation` for Efficient QAT"
        )
        bit_config = interface.bit_allocation
        bit_config["layers_name_prefix"] = layers_name_prefix
    else:
        logger.info(
            "No Bit Allocation Config found in `interface` "
            f"using bit_width={config.quantization.qat.w_bits} for Efficient QAT"
        )

        bit_config["layers_name_prefix"] = layers_name_prefix
        for i in range(len(model.layers)):
            bit = config.quantization.qat.w_bits
            layer_name = f"{layers_name_prefix}.{i}"
            layer = model.layers[i]
            full = find_layers(layer)
            sequential = [list(full.keys())]
            for names in sequential:
                subset = {n: full[n] for n in names}
                for name in subset:
                    full_name = layer_name + "." + name
                    bit_config[full_name] = bit

    # init logger and output dirs
    # Only the main rank writes shared outputs; others wait at barrier below.
    if is_main_process() or not distributed:
        if config.output_dir:
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        if qat_config.cache_dir:
            Path(qat_config.cache_dir).mkdir(parents=True, exist_ok=True)
        if qat_config.save_quant_dir:
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    barrier()

    model_tag = model_id.split("/")[-1]

    # Freeze all model parameters (no gradient updates)
    for param in model.model.parameters():
        param.requires_grad = False

        # quantization

    logger.info("=== start quantization ===")
    logger.info(
        "EQAT: using calibration dataset '%s' (train_size=%d, val_size=%d)",
        qat_config.dataset_name,
        qat_config.train_size,
        qat_config.val_size,
    )
    tick = time.time()
    # load calibration dataset
    dataset_tag = _sanitize_cache_component(str(qat_config.dataset_name))
    cache_prefix = (
        f"{qat_config.cache_dir}/"
        f"dataloader_{model_tag}_{dataset_tag}_{qat_config.train_size}_{qat_config.val_size}_{qat_config.training_seqlen}"
    )
    cache_trainloader = f"{cache_prefix}_train.cache"
    cache_valloader = f"{cache_prefix}_val.cache"

    # Load cached dataloaders if available
    cache_exists = os.path.exists(cache_trainloader) and os.path.exists(cache_valloader)
    if cache_exists:
        trainloader = torch.load(cache_trainloader)
        valloader = torch.load(cache_valloader)
        if is_main_process() or not distributed:
            logger.info(f"load trainloader from {cache_trainloader}")
            logger.info(f"load valloader from {cache_valloader}")
    else:
        # Main rank builds and caches loaders; other ranks load after the barrier.
        if is_main_process() or not distributed:
            if is_multimodal:
                trainloader, valloader = get_vl_dataset(
                    processor,
                    qat_config.dataset_name,
                    qat_config.train_size,
                    qat_config.val_size,
                    seed=getattr(qat_config, "seed", 0),
                    max_length=qat_config.training_seqlen,
                )
            else:
                trainloader, valloader = get_llm_dataset(
                    tokenizer,
                    qat_config.dataset_name,
                    qat_config.train_size,
                    qat_config.val_size,
                    _RANDOM_SEED,
                    qat_config.training_seqlen,
                    test_only=False,
                )
            torch.save(trainloader, cache_trainloader)
            torch.save(valloader, cache_valloader)
        barrier()
        if not (is_main_process() or not distributed):
            trainloader = torch.load(cache_trainloader)
            valloader = torch.load(cache_valloader)

    block_device = (
        # Pin each rank to its local GPU when running distributed.
        f"cuda:{local_rank}"
        if distributed and torch.cuda.is_available()
        else config.device
    )

    block_ap(
        model=model,
        config=qat_config,
        pad_token_id=pad_token_id,
        wbits_config=bit_config,
        trainloader=trainloader,
        valloader=valloader,
        device=block_device,
        output_dir=str(config.output_dir),
    )

    barrier()
    logger.info(f"Time taken for QAT: {(time.time() - tick):.2f}s")

    # final clean-up and save
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if qat_config.save_quant_dir and main_process:
        logger.info("Saving model after Block_AP")
        model_path = config.output_dir / f"{model.model_id}_block_ap"
        model.model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)
    barrier()

    return model
