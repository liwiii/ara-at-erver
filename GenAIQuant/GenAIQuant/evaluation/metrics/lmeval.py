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

from logging import ERROR
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lm_eval
from lm_eval.models.huggingface import HFLM, eval_logger
from lm_eval.tasks import TaskManager
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import is_distributed, is_main_process

from ..utils import print_results_table
from .base import EvaluationAPI

if TYPE_CHECKING:
    from transformers.modeling_utils import PreTrainedModel
    from transformers.processing_utils import ProcessorMixin


eval_logger.setLevel(ERROR)

for handler in eval_logger.handlers:
    handler.setLevel(ERROR)


class LMEval(EvaluationAPI):
    """
    Evaluation class to check the performance of model against the language model
    evaluation metrics.

    Inherits the 'EvaluationAPI' abstract class.
    """

    _json_file_name = "lm_eval.json"
    _log_samples = False
    _confirm_run_unsafe_code = True
    _cache_requests = True
    # fmt: off
    _valid_task_kwargs = (
        "num_fewshot", "batch_size", "max_batch_size", "device", "use_cache",
        "cache_requests", "rewrite_requests_cache", "delete_requests_cache", "limit",
        "samples", "bootstrap_iters", "check_integrity", "write_out", "log_samples",
        "evaluation_tracker", "system_instruction", "apply_chat_template",
        "fewshot_as_multiturn", "gen_kwargs", "task_manager", "verbosity",
        "predict_only", "random_seed", "numpy_random_seed", "torch_random_seed",
        "fewshot_random_seed", "confirm_run_unsafe_code", "metadata",
    )
    _valid_model_kwargs = ("batch_size", "max_batch_size")
    # fmt: on
    _samples_dir_name = "lm_eval_samples"

    def __init__(self, tasks: dict[str, Any]):
        """
        Initialization of the LMEval class
        """
        super().__init__(tasks)

    def evaluate(
        self,
        model: PreTrainedModel,
        processor: ProcessorMixin | PreTrainedTokenizer | PreTrainedTokenizerFast,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        """
        Evaluate the model on the specified lm-eval task.
        """
        assert isinstance(processor, (PreTrainedTokenizer, PreTrainedTokenizerFast))

        task_manager = TaskManager()
        distributed = is_distributed()
        # Keep all ranks on the same task to enable sample-level sharding in lm-eval.
        task_items = list(self.tasks.items())

        local_results: dict[str, dict[str, Any]] = {}

        for task_name, task_config in task_items:
            kwargs_are_valid = True

            task_kwargs = {}
            if task_config is not None and (
                kwargs_are_valid := self._validate_task_kwargs(task_config)
            ):
                task_kwargs = {**task_config}

            lm_eval_model_kwargs = {
                key: value
                for key, value in task_kwargs.items()
                if key in self._valid_model_kwargs
            }

            # Wrapping the model under HFLM is required step for LM_Eval
            lm_eval_model = HFLM(
                pretrained=model, tokenizer=processor, **lm_eval_model_kwargs
            )

            if not kwargs_are_valid:
                logger.warning(
                    f"Invalid task kwargs. Valid keys are {task_config.keys()}"
                    f"\n\t  -- {task_name} will be skipped"
                )
                continue

            log_samples = task_kwargs.get("log_samples", self._log_samples)
            task_kwargs["confirm_run_unsafe_code"] = self._confirm_run_unsafe_code
            task_kwargs["cache_requests"] = self._cache_requests and not distributed
            task_kwargs["log_samples"] = log_samples

            # we're manually handling saving samples to disks, so will disable this
            # functionality from within lm_eval
            # task_kwargs["log_samples"] = self._log_samples

            logger.info(f"Evaluating model on {task_name}")
            evaluation_output = lm_eval.simple_evaluate(
                model=lm_eval_model,
                tasks=[task_name],
                task_manager=task_manager,
                **task_kwargs,
            )

            if evaluation_output is None:
                continue

            local_results[task_name] = evaluation_output["results"]

            if is_main_process() and output_dir is not None:
                self._save_results(local_results, output_dir)
                logger.info(f"Saved Results of {task_name} to {output_dir.as_posix()}")

                if log_samples:
                    samples_dir = output_dir / self._samples_dir_name
                    logger.info(
                        f"Saving samples of {task_name} to {samples_dir.as_posix()}"
                    )
                    self._save_samples(task_name, evaluation_output, output_dir)

            results = local_results

            if is_main_process():
                print_results_table(results)

        return results

    def _save_samples(self, task_name: str, evaluation_output: dict, output_dir: Path):
        """
        MMLU (grouped subtasks)
        Normal Tasks
        """

        all_samples = evaluation_output.get("samples", {})

        # MMLU (grouped subtasks)
        if task_name == "mmlu":
            for subtask_name, samples in all_samples.items():
                if subtask_name.startswith("mmlu_"):
                    filtered = self._extract_samples(samples)
                    self._save_task_samples(subtask_name, filtered, output_dir)

        # other Tasks
        else:
            samples = all_samples.get(task_name, [])
            filtered = self._extract_samples(samples)
            self._save_task_samples(task_name, filtered, output_dir)

    def _extract_samples(self, samples: list[dict]) -> list[dict]:
        """
        Clean Extraction Logic
        """

        filtered_samples = []

        for s in samples:
            prompt = None
            if s.get("arguments"):
                prompt = s["arguments"][0]

            raw_prediction = None
            if s.get("resps"):
                raw_prediction = s["resps"][0]

            filtered_prediction = None
            if s.get("filtered_resps"):
                filtered_prediction = s["filtered_resps"][0]

            filtered_samples.append(
                {
                    "doc_id": s.get("doc_id"),
                    "prompt": prompt,
                    "doc": s.get("doc"),
                    "ground_truth": s.get("target"),
                    "raw_prediction": raw_prediction,
                    "filtered_prediction": filtered_prediction,
                    "correct": s.get("acc"),
                    "metrics": s.get("metrics"),
                }
            )

        return filtered_samples
