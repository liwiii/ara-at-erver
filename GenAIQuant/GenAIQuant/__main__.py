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

import multiprocessing as mp
from multiprocessing import get_context
from typing import Callable

from .cli.overrides import apply_cli_overrides
from .config import Config
from .evaluation import evaluate_full_precision_model
from .logger import logger
from .processes import (
    evaluation_pipeline_process,
    observatory_pipeline_process,
    quantization_pipeline_process,
)
from .utils import normalize_model_id, print_config
from .utils.arg_parser import parse_args
from .utils.distributed import disable_distributed, get_rank, get_world_size


def _should_skip_quantization(
    config: Config, skip_quantization: bool
) -> tuple[bool, str | None]:
    if skip_quantization:
        return True, "`skip-quantization` argument supplied"

    if (
        config.evaluation is not None
        and config.evaluation.dequantized_model_path is not None
    ):
        return True, (
            "External dequantized model path provided -- "
            "Skipping quantization pipeline"
        )

    return False, None


def _run_stage(
    *,
    stage_name: str,
    target: Callable[[str, Config], None],
    model_id: str,
    config: Config,
    inline: bool,
) -> bool:
    logger.info(f"Starting {stage_name}")

    if inline:
        try:
            target(model_id, config)
        except Exception:
            logger.exception(f"{stage_name.capitalize()} failed")
            return False
        logger.info(f"{stage_name.capitalize()} completed")
        return True

    stage_process = get_context("spawn").Process(target=target, args=(model_id, config))
    stage_process.start()
    stage_process.join()

    if stage_process.exitcode != 0:
        logger.error(f"{stage_name.capitalize()} failed")
        return False

    logger.info(f"{stage_name.capitalize()} completed")
    return True


def main():
    args = parse_args()

    skip_evaluation = args.skip_evaluation
    evaluate_fp = args.evaluate_fp

    config = Config.from_file(args.config)
    config = apply_cli_overrides(config, args)
    model_id = args.model

    normalized_model_id = normalize_model_id(model_id)

    config.output_dir = config.output_dir / normalized_model_id

    print_config(config)

    world_size = get_world_size()
    rank = get_rank()
    launched_with_torchrun = world_size > 1

    if evaluate_fp:
        if config.evaluation is None:
            logger.info(
                "No evaluation config found -- Skipping "
                "Evaluation on Full Precision Model"
            )
            return

        if config.evaluation.dequantized_model_path is not None:
            logger.info(
                "External dequantized model path is ignored when "
                "running full precision evaluation"
            )

        if not _run_stage(
            stage_name="full precision evaluation pipeline",
            target=evaluate_full_precision_model,
            model_id=model_id,
            config=config,
            inline=launched_with_torchrun,
        ):
            return

        return

    if args.observatory:
        if config.observatory is None:
            logger.info("No observatory config found -- Skipping Observatory")
            return

        if launched_with_torchrun and rank != 0:
            logger.info("Non-main rank skipping observatory pipeline")
            return

        disable_distributed()
        if not _run_stage(
            stage_name="observatory pipeline",
            target=observatory_pipeline_process,
            model_id=model_id,
            config=config,
            inline=launched_with_torchrun,
        ):
            return

        return

    skip_quantization, skip_quantization_reason = _should_skip_quantization(
        config, args.skip_quantization
    )

    if not skip_quantization:
        if not _run_stage(
            stage_name="quantization pipeline",
            target=quantization_pipeline_process,
            model_id=model_id,
            config=config,
            inline=launched_with_torchrun,
        ):
            return
    else:
        assert skip_quantization_reason is not None
        logger.info(skip_quantization_reason)

    if config.evaluation is None:
        logger.info("No Evaluation Config found -- Skipping Evaluation")
        return

    if skip_evaluation:
        logger.info("`skip-evaluation` arguement supplied -- Skipping Evaluation")
        return

    if not _run_stage(
        stage_name="evaluation pipeline",
        target=evaluation_pipeline_process,
        model_id=model_id,
        config=config,
        inline=launched_with_torchrun,
    ):
        return


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
