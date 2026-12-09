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

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .constants import DEFAULT_FATAL_PATTERNS, DEFAULT_TRANSIENT_PATTERNS


class RetryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_retries: int = 1
    delay_seconds: float = 30.0
    retry_unknown_failures: bool = True
    transient_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_TRANSIENT_PATTERNS)
    )
    fatal_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_FATAL_PATTERNS)
    )


class RegressionRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    model: str | None = None
    config: Path | None = None
    command: list[str] | None = None
    output_dir: Path | None = None
    cwd: Path | None = None
    env: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)
    skip_evaluation: bool = False
    skip_quantization: bool = False
    evaluate_fp: bool = False
    observatory: bool = False
    device: str | None = None
    device_map: str | None = None
    limit: int | None = None
    timeout_seconds: float | None = None
    max_retries: int | None = None
    retry_delay_seconds: float | None = None

    @model_validator(mode="after")
    def validate_run(self) -> "RegressionRunConfig":
        if self.command is None and not (self.model and self.config):
            raise ValueError(
                "Each run must define either `command` or both `model` and `config`."
            )
        return self


class RegressionSuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite_name: str = "regression"
    output_root: Path = Path("regression_runs")
    working_dir: Path | None = None
    python_executable: str = Field(default_factory=lambda: sys.executable)
    max_concurrency: int = 1
    poll_interval_seconds: float = 5.0
    stop_on_failure: bool = False
    default_timeout_seconds: float | None = None
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    env: dict[str, str] = Field(default_factory=dict)
    runs: list[RegressionRunConfig]

    @model_validator(mode="after")
    def validate_suite(self) -> "RegressionSuiteConfig":
        run_ids = [run.id for run in self.runs]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("Run ids must be unique within a regression suite.")
        return self

    @classmethod
    def from_file(cls, path: Path | str) -> "RegressionSuiteConfig":
        source_path = Path(path)
        raw = source_path.read_text(encoding="utf-8")
        if source_path.suffix.lower() == ".json":
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
        suite = cls.model_validate(data)
        suite._resolve_paths(source_path.parent.resolve())
        return suite

    def _resolve_paths(self, base_dir: Path) -> None:
        if not self.output_root.is_absolute():
            self.output_root = (base_dir / self.output_root).resolve()
        if self.working_dir is not None and not self.working_dir.is_absolute():
            self.working_dir = (base_dir / self.working_dir).resolve()

        for run in self.runs:
            if run.config is not None and not run.config.is_absolute():
                run.config = (base_dir / run.config).resolve()
            if run.cwd is not None and not run.cwd.is_absolute():
                run.cwd = (base_dir / run.cwd).resolve()
