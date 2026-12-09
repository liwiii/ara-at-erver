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
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from transformers.processing_utils import ProcessorMixin

from .compat import install_vlmeval_import_shims

install_vlmeval_import_shims()

from vlmeval.inference import infer_data_job  # noqa: E402
from vlmeval.inference_mt import infer_data_job_mt  # noqa: E402
from vlmeval.inference_video import infer_data_job_video  # noqa: E402

from GenAIQuant.logger import logger  # noqa: E402
from GenAIQuant.utils import CACHE_DIR  # noqa: E402
from GenAIQuant.utils.distributed import is_distributed, is_main_process  # noqa: E402

from ...utils import print_results_table  # noqa: E402
from ..base import EvaluationAPI  # noqa: E402
from .build_dataset import build_dataset_from_config  # noqa: E402
from .custom_model import CustomVLM  # noqa: E402

if TYPE_CHECKING:
    from transformers.modeling_utils import PreTrainedModel
    from transformers.tokenization_utils import PreTrainedTokenizer
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

torch.set_float32_matmul_precision("high")
torch.set_grad_enabled(True)


def is_single_nested(d):
    for v in d.values():
        if isinstance(v, dict):
            return False

    return True


def remove_numpy(d):
    for key, value in d.items():
        if isinstance(value, np.ndarray):
            data = value.tolist()
            if len(data) == 1:
                data = data[0]
            d[key] = data
        elif isinstance(value, (np.generic,)):
            d[key] = value.item()
        elif isinstance(value, dict):
            d[key] = remove_numpy(value)
    return d


class VLMEval(EvaluationAPI):
    """
    Visual-Language Model (VLM) evaluation class inspired from actual VLMEval ToolKit
    for handling multi-modal datasets and producing benchmark results on pre-loaded
    model

    This class extends the generic `Evaluation` base class to evaluate Visual-Language
    Models (VLMs) on multiple datasets defined in a task configuration.
    It supports various data modalities (e.g., images, videos, multi-turn text)
    and generates formatted result files along with human-readable evaluation reports.

    Key Features:
        - Loads and processes benchmark datasets using predefined configurations.
        - Supports multi-turn datasets and video-based evaluations.
        - Generates results in `.xlsx` or `.tsv` formats, depending on dataset type.
        - Creates task-specific reports and, when applicable, prepares results for
          official leaderboard submissions.
    """

    _json_file_name = "vlm_eval.json"
    _valid_task_kwargs = ("num_samples", "dataset", "class", "fps", "nframe", "pack")

    def __init__(
        self,
        tasks: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
        fallback_generation_config: dict[str, Any] | None = None,
    ):
        """
        Initialization of the LMEval class
        """
        super().__init__(tasks)
        self.generation_config = generation_config or {}
        self.fallback_generation_config = fallback_generation_config or {}

    def _sanitize_results(self, dataset_name, results):
        results_json = None
        if isinstance(results, pd.DataFrame):
            if "split" in results.columns:
                results_json = results.set_index("split").T.to_dict()
            else:
                results.index = results.index.astype(str)
                results_json = results.T.to_dict()

        if results_json is not None:
            results = results_json

        remove_numpy(results)

        if is_single_nested(results):
            results = {dataset_name: results}

        return results

    def evaluate(
        self,
        model: PreTrainedModel,
        processor: ProcessorMixin | PreTrainedTokenizer | PreTrainedTokenizerFast,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        """
        Evaluate a vision-language model across multiple VLMEvalKit benchmark datasets.

        This method wraps the provided model in a CustomVLM interface, runs inference
        on each configured dataset, and collects evaluation metrics. Results are cached
        and optionally saved to disk.

        Args:
            model: The pre-trained model to evaluate (typically a vision-language model).
            processor: The processor/tokenizer associated with the model. Must be a
                ProcessorMixin for vision-language tasks.
            output_dir: Optional directory where evaluation results will be saved.
                If None, results are only cached in the default cache directory.

        Returns:
            A nested dictionary mapping dataset names to their evaluation metrics.
            Structure: {dataset_name: {metric_name: metric_value, ...}, ...}

        Workflow:
            1. Wraps the model with CustomVLM for VLMEvalKit compatibility.
            2. Iterates through each dataset configured in self.tasks.
            3. Builds the dataset using VLMEvalKit's dataset builder.
            4. Determines output format based on dataset type (.xlsx or .tsv).
            5. Runs inference using the appropriate handler:
               - infer_data_job_video: for video modality datasets
               - infer_data_job_mt: for multi-turn (MT) conversational datasets
               - infer_data_job: for standard image-text datasets
            6. Evaluates predictions using dataset-specific evaluation methods.
            7. Sanitizes and aggregates results across all datasets.
            8. Saves results to output_dir if provided.
            9. Prints a summary table of all results.

        Note:
            - All intermediate results are cached in vlmevalkit_cache subdirectory.
            - Model name is hardcoded as "GenAIQuant" for cache file naming.
            - The processor must be a ProcessorMixin instance (assertion enforced).
        """
        assert isinstance(processor, ProcessorMixin)

        distributed = is_distributed()
        main_process = (not distributed) or is_main_process()

        vlm_model = CustomVLM(
            model,
            processor,
            generation_config=self.generation_config,
            fallback_generation_config=self.fallback_generation_config,
        )

        results = {}

        result_cache_dir = Path(CACHE_DIR)

        model_name = "GenAIQuant"  # kept for vlmevalkit compatibility purposes

        if output_dir is not None:
            result_cache_dir = output_dir

        result_cache_dir = result_cache_dir / "vlmevalkit_cache"
        os.makedirs(result_cache_dir, exist_ok=True)

        for dataset_name, dataset_config in self.tasks.items():
            if not self._validate_task_kwargs(dataset_config):
                logger.warning(
                    f"Invalid task kwargs. Valid keys are {dataset_config.keys()}"
                    f"\n\t  -- {dataset_name} will be skipped"
                )
                continue

            dataset = build_dataset_from_config(self.tasks, dataset_name)

            if dataset is None:
                logger.error(
                    f"Empty dataset: {dataset_name} -- This task will be skipped"
                )
                continue

            if "num_samples" in dataset_config:
                dataset.data = dataset.data.head(dataset_config["num_samples"])

            result_file_base = f"{model_name}_{dataset_name}.xlsx"

            # Handling Multi-Turn Dataset
            if dataset.TYPE == "MT":
                result_file_base = result_file_base.replace(".xlsx", ".tsv")

            result_file = result_cache_dir / result_file_base

            # Perform the Inference
            if dataset.MODALITY == "VIDEO":
                vlm_model = infer_data_job_video(
                    vlm_model,
                    work_dir=result_cache_dir,
                    model_name=model_name,
                    dataset=dataset,
                    result_file_name=result_file.name,
                    verbose=False,
                    use_vllm=False,
                )
            elif dataset.TYPE == "MT":
                vlm_model = infer_data_job_mt(
                    vlm_model,
                    work_dir=result_cache_dir,
                    model_name=model_name,
                    dataset=dataset,
                    verbose=False,
                    use_vllm=False,
                )
            else:
                vlm_model = infer_data_job(
                    vlm_model,
                    work_dir=result_cache_dir,
                    model_name=model_name,
                    dataset=dataset,
                    verbose=False,
                    use_vllm=False,
                )

            # Only rank 0 evaluates/saves to avoid contention on shared result files.
            if not main_process:
                continue

            eval_results = dataset.evaluate(result_file.as_posix())
            sanitized_results = self._sanitize_results(dataset_name, eval_results)

            results[dataset_name] = sanitized_results

            if output_dir is not None:
                logger.info(
                    f"Saving Results of {dataset_name} to {output_dir.as_posix()}"
                )
                self._save_results(results, output_dir)

        if main_process:
            print_results_table(results)

        return results
