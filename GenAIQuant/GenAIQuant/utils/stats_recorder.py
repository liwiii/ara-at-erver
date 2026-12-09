# Copyright 2026 NXP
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

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from filelock import FileLock

from .distributed import is_main_process

RUNTIME_LOGGER_FILENAME = "runtime_logs.json"


@dataclass
class RuntimeStatistics:
    time_taken: float
    max_vram_usage: int | None


class StatsRecorder:
    """
    A utility class for recording and tracking runtime statistics of code blocks.

    This class provides functionality to measure and persistently log runtime
    and VRAM usage for different code sections across multiple executions.
    Measurements are stored in a JSON file with thread-safe file locking.

    Attributes:
        output_dir (Path): Directory where runtime logs will be stored.
        path (Path): Full path to the runtime statistics JSON file.
        lock_path (Path): Path to the lock file for thread-safe file access.

    Example:
        ```python
        from pathlib import Path
        from GenAIQuant.utils.stats_recorder import StatsRecorder

        # Initialize stats recorder
        recorder = StatsRecorder(Path('./logs'))

        # Measure a code block's runtime and VRAM usage
        with recorder.measure('model_training'):
            train_model()  # Your training function

        # Measure another code block
        with recorder.measure('data_preprocessing'):
            preprocess_data()


        ```
    """

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.path = output_dir / RUNTIME_LOGGER_FILENAME
        self.lock_path = self.path.with_suffix(".lock")

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_record(self) -> dict[str, RuntimeStatistics]:
        with FileLock(self.lock_path):
            if self.path.exists():
                with open(self.path, "r") as f:
                    try:
                        data = {
                            key: RuntimeStatistics(**value)
                            for key, value in json.load(f).items()
                        }
                    except json.JSONDecodeError:
                        data = {}
            else:
                data = {}

            return data

    def _save_record(self, data: dict[str, RuntimeStatistics]) -> None:
        if not is_main_process():
            return

        json_data = {key: asdict(value) for key, value in data.items()}
        temp_path = self.path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(json_data, f, indent=4)
        temp_path.replace(self.path)

    def record(self, name: str, stat: RuntimeStatistics):
        if not is_main_process():
            return

        data = self._load_record()
        data[name] = stat
        self._save_record(data)

    def measure(self, name: str):
        """Creates a context manager for measuring runtime and VRAM usage of a code block.

        This method allows tracking the execution time and maximum VRAM consumption
        for a specific code section. It can be used as a context manager with the 'with'
        statement.

        Args:
            name (str): A unique identifier for the measured code block.
                        Used to record and distinguish different measurements.

        Returns:
            Context: A context manager object that tracks runtime and VRAM usage.
        """

        class Context:
            measure_vram: bool
            start_time: float

            def __enter__(self_inner):
                self_inner.start_time = time.time()
                self_inner.measure_vram = torch.cuda.is_available()
                return self_inner

            def __exit__(self_inner, exc_type, exc_value, traceback):
                if not is_main_process():
                    # Prevent multiple endpoints for recording statistics in case of
                    # distributed runs
                    return

                end_time = time.time()

                vram_used = (
                    torch.cuda.max_memory_allocated() // (1024 * 1024)
                    if self_inner.measure_vram
                    else None
                )

                runtime = end_time - self_inner.start_time

                stat = RuntimeStatistics(
                    time_taken=runtime,
                    max_vram_usage=vram_used,
                )
                self.record(name, stat)

        return Context()
