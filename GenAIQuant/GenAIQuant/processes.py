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

import torch

from .config import Config
from .evaluation import run_qdq_and_evaluate
from .interfaces.base import ModuleInterface
from .logger import logger
from .model_preparer import ModelPreparer
from .model_preparer.utils import ModelType
from .pipeline.pipeline import PipelineBuilder
from .utils import StatsRecorder
from .utils.distributed import (
    barrier,
    cleanup_distributed,
    is_distributed,
    is_main_process,
)


def quantization_pipeline_process(model_id: str, config: Config):
    model = ModelPreparer(model_id=model_id, config=config).prepare()

    processor = None
    tokenizer = None

    if model.meta.model_type == ModelType.VLM:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)

    interface = ModuleInterface(model=model, processor=processor, tokenizer=tokenizer)
    pipeline = PipelineBuilder().build_from_config(config)

    recorder = StatsRecorder(config.output_dir)
    with recorder.measure(quantization_pipeline_process.__name__):
        interface = pipeline.run(interface=interface)

    if is_main_process():
        interface.save(config.output_dir)
    barrier()

    logger.info(
        "Max GPU memory allocated:"
        f" {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB"
    )


def observatory_pipeline_process(model_id: str, config: Config):
    from .observatory import Observatory

    model = ModelPreparer(model_id=model_id, config=config).prepare()

    processor = None
    tokenizer = None

    if model.meta.model_type == ModelType.VLM:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)

    observatory = Observatory(model=model, config=config)
    observatory.run(tokenizer=tokenizer, processor=processor)

    logger.info(
        "Max GPU memory allocated:"
        f" {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB"
    )


def evaluation_pipeline_process(model_id: str, config: Config):
    assert config.evaluation is not None

    try:
        recorder = StatsRecorder(config.output_dir)
        with recorder.measure(evaluation_pipeline_process.__name__):
            run_qdq_and_evaluate(model_id, config)

        logger.info(
            "Max GPU memory allocated:"
            f" {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB"
        )
    finally:
        # Ensure NCCL process group is cleaned up to avoid shutdown warnings.
        if is_distributed():
            cleanup_distributed()
