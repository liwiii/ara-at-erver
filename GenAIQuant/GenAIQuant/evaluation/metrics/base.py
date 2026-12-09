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

import json
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import pandas

from GenAIQuant.logger import logger

if TYPE_CHECKING:
    from pathlib import Path

    from transformers.modeling_utils import PreTrainedModel
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils import PreTrainedTokenizer


def _json_default(value):
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            data = value.tolist()
            return data[0] if isinstance(data, list) and len(data) == 1 else data
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass

    if isinstance(value, set):
        return list(value)

    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


class EvaluationAPI(ABC):
    _json_file_name: str
    _valid_task_kwargs: tuple = ()

    """
    Class that evaluates the model on a particular task or a list of tasks.
    Tasks could be to measure the accuracy, perplexity or anyother metrics of the model.
    """

    def __init__(self, tasks: dict[str, Any]):
        """initialize the parameters for the evaluation class
        args:
            model: model to be evaluated for the task
            task: name of task or list of tasks to be evaluated. dict for vlmevalkit
                  tasks
            num_samples: number of samples to be evaluated for the task
            batchsize: batch size for the dataset
            seqlength: maximum sequence length
            device: device to run evaluation
        """
        self.tasks = tasks

    @abstractmethod
    def evaluate(
        self,
        model: PreTrainedModel,
        processor: ProcessorMixin | PreTrainedTokenizer,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        """
        abstract method that evaluates the model on a particular task or list of tasks
        """

        raise NotImplementedError("Subclasses must implement evaluate()")

    def _save_results(self, results, output_dir: Path):
        file_name = output_dir / self._json_file_name
        stored_results = {}
        if os.path.isfile(file_name):
            try:
                with open(file_name, "r") as f:
                    stored_results = json.load(f)
            except json.JSONDecodeError:
                logger.warning(
                    f"{file_name} is corrupted -- This file will be over-written "
                )
                stored_results = {}
        json_to_save = {**results, **stored_results}

        with open(file_name, "w") as f:
            json.dump(json_to_save, f, default=_json_default)

    def _save_task_samples_excel(self, task_name: str, samples: list, output_dir: Path):
        excel_dir = output_dir / "samples_excel"
        excel_dir.mkdir(parents=True, exist_ok=True)

        file_name = excel_dir / f"{task_name}.xlsx"

        # Flatten nested dicts if needed
        df = pandas.json_normalize(samples)

        df.to_excel(file_name, index=False)

    def _save_task_samples(self, task_name: str, samples: list, output_dir: Path):
        samples_dir = output_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        file_name = samples_dir / f"{task_name}.json"

        with open(file_name, "w") as f:
            json.dump(samples, f, indent=2, default=_json_default)
        # Also save Excel
        self._save_task_samples_excel(task_name, samples, output_dir)

    def _validate_task_kwargs(self, task_kwargs: dict) -> bool:
        for key in task_kwargs:
            if key not in self._valid_task_kwargs:
                return False

        return True
