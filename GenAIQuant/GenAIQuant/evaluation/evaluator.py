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

import os
from pathlib import Path
from typing import Any

from lm_eval.tasks import TaskManager
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from GenAIQuant.config import Config
from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import (
    enable_distributed,
    init_distributed_if_needed,
)

from .metrics.lmeval import LMEval
from .metrics.perplexity import SUPPORTED_PERPLEXITY_TASKS, Perplexity
from .metrics.sanity_check import SanityCheck


def _is_vlm_supported_dataset(task_name: str) -> bool:
    from .metrics.vlmevalkit.compat import install_vlmeval_import_shims

    install_vlmeval_import_shims()

    from vlmeval.dataset import SUPPORTED_DATASETS as vlm_supported_datasets

    return task_name in vlm_supported_datasets


class Evaluator:
    def __init__(
        self,
        custom_tasks: dict[str, Any],
        lm_eval_tasks: dict[str, Any],
        vlm_eval_tasks: dict[str, Any],
        perform_sanity_check: bool = False,
        vlm_generation: dict[str, Any] | None = None,
        vlm_fallback_generation: dict[str, Any] | None = None,
        sanity_check_image: str | None = None,
        enable_thinking: bool = True,
        think_end_token: str = "</think>",
    ):
        self.custom_tasks = custom_tasks
        self.lm_eval_tasks = lm_eval_tasks
        self.vlm_eval_tasks = vlm_eval_tasks
        self.perform_sanity_check = perform_sanity_check
        self.vlm_generation = vlm_generation or {}
        self.vlm_fallback_generation = vlm_fallback_generation or {}
        self.sanity_check_image = sanity_check_image
        self.enable_thinking = enable_thinking
        self.think_end_token = think_end_token

        self.lm_evaluator = LMEval(self.lm_eval_tasks) if lm_eval_tasks else None
        self.vlm_evaluator = None
        if vlm_eval_tasks:
            from .metrics.vlmevalkit.vlmevalkit import VLMEval

            self.vlm_evaluator = VLMEval(
                self.vlm_eval_tasks,
                generation_config=self.vlm_generation,
                fallback_generation_config=self.vlm_fallback_generation,
            )
        self.custom_evaluator = Perplexity(self.custom_tasks) if custom_tasks else None
        self.sanity_checker = (
            SanityCheck(
                enable_thinking=self.enable_thinking,
                think_end_token=self.think_end_token,
                image_source=self.sanity_check_image,
            )
            if self.perform_sanity_check
            else None
        )

    @staticmethod
    def build_from_config(config: Config):
        assert config.evaluation is not None

        evaluation_config = config.evaluation

        vlm_eval_tasks = {}
        lm_eval_tasks = {}
        custom_tasks = {}
        sanity_check = False

        LMEVAL_SUPPORTED_TASKS = TaskManager().all_tasks

        for task_name, task_config in evaluation_config.tasks.items():
            if task_name in SUPPORTED_PERPLEXITY_TASKS:
                custom_tasks[task_name] = task_config

            elif task_name in LMEVAL_SUPPORTED_TASKS:
                optional_keys = ["log_samples", "limit"]
                updates = {
                    key: getattr(evaluation_config, key)
                    for key in optional_keys
                    if getattr(evaluation_config, key)
                }
                if updates:
                    task_config = task_config or {}
                    task_config.update(updates)
                lm_eval_tasks[task_name] = task_config

            elif _is_vlm_supported_dataset(task_name):
                vlm_eval_tasks[task_name] = task_config

            elif task_name == "sanity_check":
                sanity_check = True

            else:
                logger.warning(
                    f"Task {task_name} Not Supported with any"
                    " Evaluation Frameworks and will be Skipped"
                )

        return Evaluator(
            custom_tasks,
            lm_eval_tasks,
            vlm_eval_tasks,
            perform_sanity_check=sanity_check,
            vlm_generation=evaluation_config.generation,
            vlm_fallback_generation=evaluation_config.fallback_generation,
            sanity_check_image=evaluation_config.sanity_check_image,
            enable_thinking=evaluation_config.enable_thinking,
            think_end_token=evaluation_config.think_end_token,
        )

    def evaluate(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer | None = None,
        processor=None,
        output_dir: Path | None = None,
    ):
        # Always attempt to initialize distributed; it becomes a no-op if WORLD_SIZE=1.
        enable_distributed()
        init_distributed_if_needed()

        if processor is None and tokenizer is None:
            raise ValueError(
                "evaluation requires either one of `tokenizer` or `processor`"
                " -- Please supply either `tokenizer`or `processor`"
            )

        if processor is not None and tokenizer is not None:
            raise ValueError(
                "evaluation requires either one of `tokenizer` or `processor`"
                " -- Supplying both is not supported"
            )

        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

        if self.sanity_checker is not None:
            logger.info("Running Sanity Checks")
            if processor is not None:
                self.sanity_checker.evaluate(model, processor, output_dir)
            elif tokenizer is not None:
                self.sanity_checker.evaluate(model, tokenizer, output_dir)

        if self.lm_evaluator is not None:
            logger.info(f"LM-Eval Tasks to run: {list(self.lm_eval_tasks.keys())}")
            if processor is not None:
                tokenizer = processor.tokenizer

            assert tokenizer is not None
            self.lm_evaluator.evaluate(model, tokenizer, output_dir)

        if self.custom_evaluator is not None:
            logger.info(f"Custom Tasks to run: {list(self.custom_tasks.keys())}")
            if processor is not None:
                tokenizer = processor.tokenizer
            assert tokenizer is not None
            self.custom_evaluator.evaluate(model, tokenizer, output_dir)

        if self.vlm_evaluator is not None:
            logger.info(f"VLM Evalkit tasks to run: {list(self.vlm_eval_tasks.keys())}")
            assert processor is not None
            self.vlm_evaluator.evaluate(model, processor, output_dir)
