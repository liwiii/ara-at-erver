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

import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TextIO

from .config import RegressionRunConfig
from .status import FailureCategory, RunStatus


@dataclass
class AttemptState:
    attempt: int
    status: RunStatus
    started_at: str | None = None
    ended_at: str | None = None
    duration_seconds: float | None = None
    pid: int | None = None
    command: list[str] = field(default_factory=list)
    log_path: str | None = None
    exit_code: int | None = None
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    retry_planned: bool = False
    used_checkpoint: bool = False


@dataclass
class RunState:
    run_id: str
    model: str | None
    config_path: str | None
    output_dir: str
    effective_output_dir: str
    status: RunStatus = RunStatus.QUEUED
    started_at: str | None = None
    ended_at: str | None = None
    duration_seconds: float | None = None
    attempt_count: int = 0
    last_heartbeat: str | None = None
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    latest_log_path: str | None = None
    runtime_stats: dict[str, Any] | None = None
    attempts: list[AttemptState] = field(default_factory=list)


@dataclass
class ActiveRun:
    spec: RegressionRunConfig
    state: RunState
    attempt_state: AttemptState
    process: subprocess.Popen[str]
    log_handle: TextIO
    started_at: datetime
    started_monotonic: float
    timeout_seconds: float | None
