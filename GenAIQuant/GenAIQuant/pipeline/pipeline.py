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
import pickle
from copy import deepcopy
from typing import List, Type

from typing_extensions import TYPE_CHECKING

from GenAIQuant.logger import logger
from GenAIQuant.observatory.config import ObservatoryStage
from GenAIQuant.utils import StatsRecorder
from GenAIQuant.utils.constants import CHECKPOINT_FOLDER
from GenAIQuant.utils.distributed import barrier, is_main_process

from ..algorithms import bit_allocation, outlier_reduction, ptq, qat
from ..config.constants import PipelineModules

if TYPE_CHECKING:
    from pathlib import Path

    from ..algorithms.base import Algorithm
    from ..config import Config
    from ..interfaces.base import ModuleInterface


_CHECKPOINT_LOAD_ERRORS = (
    FileNotFoundError,
    EOFError,
    pickle.UnpicklingError,
    OSError,
    IOError,
    ImportError,
    AttributeError,
)


_CHECKPOINT_PREFIX = "pipeline_"


def get_algo_name_from_checkpoint(checkpoint_name: str):
    ## Please check this code once ##
    ## strip functions works on sets instead of strings ##
    return checkpoint_name.lstrip(_CHECKPOINT_PREFIX).rstrip(".pkl")
    ## Please check this code once ##
    ## We can try: checkpoint_name.removeprefix(_CHECKPOINT_PREFIX).removesuffix(".pkl") ## - Works with Python 3.9+


def get_pipeline_checkpoint_filename(checkpoint_dir: Path, algorithm_name: str):
    return checkpoint_dir / f"{_CHECKPOINT_PREFIX}_{algorithm_name}.pkl"


def cleanup_pipeline_checkpoints(
    checkpoint_dir: Path, files_to_keep: list[Path] | None = None
):
    checkpoint_files: list[str] = os.listdir(checkpoint_dir)

    if files_to_keep is None:
        files_to_keep = []

    names_to_keep = {x.name for x in files_to_keep}
    files_to_delete = filter(
        lambda x: (
            x not in names_to_keep
            and x.startswith(_CHECKPOINT_PREFIX)
            and x.endswith(".pkl")
        ),
        checkpoint_files,
    )

    for file in files_to_delete:
        path = checkpoint_dir / file
        try:
            os.remove(path)
        except OSError as e:
            logger.error(
                f"Failed to delete {path}:{e} \n User will have to "
                f"cleanup checkpoints folder: {checkpoint_dir} manually",
            )


class Pipeline:
    def __init__(self, steps: List[Algorithm], output_dir: Path) -> None:
        self.pipeline: List[Algorithm] = steps
        self.interface: ModuleInterface | None = None
        self.output_dir = output_dir

        self.checkpoint_dir = output_dir / CHECKPOINT_FOLDER
        self.algo_names: list[str] = [x.get_name() for x in self.pipeline]
        self.pipeline_to_run: list[Algorithm] = deepcopy(self.pipeline)

        self.recorder = StatsRecorder(output_dir)

    def get_pipeline_progress(self) -> tuple[list[Algorithm], list[Algorithm]]:
        algos_to_run: list[Algorithm] = deepcopy(self.pipeline)
        algos_completed: list[Algorithm] = []

        if not self.checkpoint_dir.exists():
            logger.info("No checkpoint directory found -- Running full pipeline")
            return [], algos_to_run

        checkpoints = [
            name
            for name in os.listdir(self.checkpoint_dir)
            if name.endswith(".pkl")
            and name.startswith(_CHECKPOINT_PREFIX)
            and get_algo_name_from_checkpoint(name) in self.algo_names
        ]

        if not checkpoints:
            logger.info("No previous checkpoint found -- Running full pipeline")

        elif len(checkpoints) == 1:
            checkpoint_algo_name = get_algo_name_from_checkpoint(checkpoints[0])
            index = self.algo_names.index(checkpoint_algo_name)

            algos_completed = algos_to_run[: index + 1]
            algos_to_run = algos_to_run[index + 1 :]

        else:
            logger.warning(
                "Too many checkpoints found. Loading most recent checkpoint"
                ", but this checkpoint might be corrupted"
            )

            index = max(
                [
                    self.algo_names.index(get_algo_name_from_checkpoint(item))
                    for item in checkpoints
                ]
            )

            algos_completed = algos_to_run[: index + 1]
            algos_to_run = algos_to_run[index + 1 :]

        return algos_completed, algos_to_run

    def dump_checkpoint(self, algorithm_name: str) -> None:
        # In torchrun launches, keep checkpoint writes single-writer (rank0).
        if not is_main_process():
            return

        checkpoint_file = get_pipeline_checkpoint_filename(
            self.checkpoint_dir, algorithm_name
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        retry_attempts = 3

        for attempt in range(retry_attempts):
            try:
                with open(checkpoint_file, "wb") as f:
                    pickle.dump(self.interface, f)

                cleanup_pipeline_checkpoints(
                    self.checkpoint_dir, files_to_keep=[checkpoint_file]
                )

                return

            except (OSError, pickle.PicklingError, TypeError) as e:
                logger.error(
                    f"Failed to save checkpoint (attempt {attempt + 1}/{3}): \n{e}"
                )

        logger.error("Failed to save checkpoint after multiple attempts.")

    def load_checkpoint(self, algorithm_name: str) -> ModuleInterface | None:
        checkpoint_file = get_pipeline_checkpoint_filename(
            self.checkpoint_dir, algorithm_name
        )
        logger.info(f"Loading checkpoint for {algorithm_name} from {checkpoint_file}")

        try:
            with open(checkpoint_file, "rb") as f:
                interface = pickle.load(f)

        except _CHECKPOINT_LOAD_ERRORS as error:
            logger.exception(
                f"Failed to load checkpoint for {algorithm_name}"
                f"\n{error}"
                "\nRunning full pipeline"
            )
            interface = None

        return interface

    def run(self, interface: ModuleInterface, **kwargs) -> ModuleInterface:
        self.interface = interface
        assert self.interface is not None

        algos_completed, algos_to_run = self.get_pipeline_progress()

        if algos_completed:
            completed_names = [x.get_name() for x in algos_completed]
            logger.info(f"Following algorithms already completed: {completed_names}")

            interface_option = self.load_checkpoint(algos_completed[-1].get_name())

            if interface_option is not None:
                self.interface = interface_option
            else:
                algos_to_run = self.pipeline

        for algorithm in algos_to_run:
            algorithm_name = algorithm.get_name()

            logger.info(f"Running Algorithm: `{algorithm_name.capitalize()}`")

            with self.recorder.measure(algorithm_name):
                self.interface = algorithm.forward(self.interface)

            if is_main_process():
                self.dump_checkpoint(algorithm_name)
            barrier()

        return self.interface


class PipelineBuilder:
    def __init__(self) -> None:
        self.pipeline: List[Type[Algorithm]] = []
        self.config: Config | None = None

    def _resolve_algorithm_class(
        self, algorithm: str | Type[Algorithm]
    ) -> Type[Algorithm]:
        if isinstance(algorithm, str):
            modules = [outlier_reduction, bit_allocation, ptq, qat]

            for module in modules:
                if algorithm in module.__all__:
                    return getattr(module, algorithm)
            raise ValueError(f"Algorithm `{algorithm}` is not available.")
        return algorithm

    def add(self, algorithm: str | Type[Algorithm]) -> "PipelineBuilder":
        if not (
            isinstance(algorithm, str)
            or (isinstance(algorithm, type) and issubclass(algorithm, Algorithm))
        ):
            raise TypeError(
                "Algorithm must be of type str, or a subclass of Algorithm."
            )

        algorithm_class = self._resolve_algorithm_class(algorithm)
        self.pipeline.append(algorithm_class)
        return self

    # Commenting out this function because it does not implement
    # correct functionality at the moment. We can bring this back
    # (with correct functinoality) when we work on Python API
    # def build(self) -> "Pipeline":
    #     return Pipeline(self.pipeline)

    def build_from_config(self, config: Config) -> Pipeline:
        self.config = config

        initialized_pipeline: list[Algorithm] = []

        modules_list = config.quantization.pipeline

        # Determine which observatory stages are requested
        obs_stages: set[str] = set()
        if config.observatory is not None:
            obs_stages = set(config.observatory.stages)

        def _maybe_insert_observatory(stage_name: str) -> None:
            if stage_name in obs_stages:
                from GenAIQuant.observatory.step import ObservatoryStep

                initialized_pipeline.append(ObservatoryStep(config, stage_name))

        if PipelineModules.OUTLIER_REDUCTION in modules_list:
            _maybe_insert_observatory(ObservatoryStage.BEFORE_OUTLIER_REDUCTION.value)
            initialized_pipeline.append(
                self._resolve_algorithm_class(
                    config.quantization.outlier_reduction.algorithm
                )(config)
            )
            _maybe_insert_observatory(ObservatoryStage.AFTER_OUTLIER_REDUCTION.value)

        if PipelineModules.BIT_ALLOCATION in modules_list:
            _maybe_insert_observatory(ObservatoryStage.BEFORE_BIT_ALLOCATION.value)
            initialized_pipeline.append(
                self._resolve_algorithm_class(
                    config.quantization.bit_allocation.algorithm
                )(config)
            )
            _maybe_insert_observatory(ObservatoryStage.AFTER_BIT_ALLOCATION.value)

        if PipelineModules.PTQ in modules_list:
            _maybe_insert_observatory(ObservatoryStage.BEFORE_PTQ.value)
            initialized_pipeline.append(
                self._resolve_algorithm_class(
                    config.quantization.ptq.algorithm
                )(config)
            )
            _maybe_insert_observatory(ObservatoryStage.AFTER_PTQ.value)

        if PipelineModules.QAT in modules_list:
            _maybe_insert_observatory(ObservatoryStage.BEFORE_QAT.value)
            initialized_pipeline.append(
                self._resolve_algorithm_class(
                    config.quantization.qat.algorithm
                )(config)
            )
            _maybe_insert_observatory(ObservatoryStage.AFTER_QAT.value)

        return Pipeline(initialized_pipeline, config.output_dir)
