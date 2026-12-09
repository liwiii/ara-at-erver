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
import os
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from heapq import heappop, heappush
from pathlib import Path
from typing import Any

from .config import RegressionRunConfig, RegressionSuiteConfig
from .constants import RUNTIME_LOG_FILENAME
from .state import ActiveRun, AttemptState, RunState
from .status import FailureCategory, RunStatus
from .utils import isoformat, normalize_model_id, utc_now


class RegressionRunner:
    STATE_FILENAME = "regression_state.json"

    def __init__(self, suite: RegressionSuiteConfig) -> None:
        self.suite = suite
        self.output_root = suite.output_root
        self.logs_dir = self.output_root / "logs"
        self.state_path = self.output_root / self.STATE_FILENAME
        self._states: dict[str, RunState] = {}
        self._state_started_at = utc_now()
        self._state_ended_at: datetime | None = None
        self._terminal_failure_seen = False

    def run(self) -> int:
        self._prepare_layout()
        scheduled_runs: list[tuple[float, int, str]] = []
        sequence = 0

        for run in self.suite.runs:
            state = self._build_initial_state(run)
            self._states[run.id] = state
            heappush(scheduled_runs, (time.monotonic(), sequence, run.id))
            sequence += 1

        active_runs: dict[str, ActiveRun] = {}
        self._persist_state()

        while scheduled_runs or active_runs:
            self._launch_ready_runs(scheduled_runs, active_runs)

            finished_run_ids = []
            sleep_budget = self.suite.poll_interval_seconds

            for run_id, active in active_runs.items():
                if self._timed_out(active):
                    self._terminate_process(active)

                exit_code = active.process.poll()
                if exit_code is None:
                    active.state.last_heartbeat = isoformat(utc_now())
                    continue

                finished_run_ids.append(run_id)
                retry_delay = self._finalize_attempt(active, exit_code)
                if retry_delay is not None:
                    heappush(
                        scheduled_runs,
                        (time.monotonic() + retry_delay, sequence, run_id),
                    )
                    sequence += 1

            for run_id in finished_run_ids:
                active_runs.pop(run_id)

            self._persist_state()

            if active_runs:
                time.sleep(self.suite.poll_interval_seconds)
                continue

            if scheduled_runs:
                next_due = max(0.0, scheduled_runs[0][0] - time.monotonic())
                if next_due > 0:
                    time.sleep(min(next_due, sleep_budget))

        self._state_ended_at = utc_now()
        self._persist_state()
        return 0 if not self._has_failures() else 1

    def _prepare_layout(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def _build_initial_state(self, run: RegressionRunConfig) -> RunState:
        launch_output_dir = self._get_launch_output_dir(run)
        effective_output_dir = self._get_effective_output_dir(run, launch_output_dir)
        return RunState(
            run_id=run.id,
            model=run.model,
            config_path=str(run.config) if run.config is not None else None,
            output_dir=str(launch_output_dir),
            effective_output_dir=str(effective_output_dir),
        )

    def _launch_ready_runs(
        self,
        scheduled_runs: list[tuple[float, int, str]],
        active_runs: dict[str, ActiveRun],
    ) -> None:
        while (
            scheduled_runs
            and len(active_runs) < self.suite.max_concurrency
            and scheduled_runs[0][0] <= time.monotonic()
        ):
            _, _, run_id = heappop(scheduled_runs)
            if self._terminal_failure_seen and self.suite.stop_on_failure:
                continue

            spec = self._get_run_spec(run_id)
            state = self._states[run_id]
            active_runs[run_id] = self._launch_attempt(spec, state)
            self._persist_state()

    def _launch_attempt(self, run: RegressionRunConfig, state: RunState) -> ActiveRun:
        state.attempt_count += 1
        state.status = RunStatus.RUNNING
        now = utc_now()
        if state.started_at is None:
            state.started_at = isoformat(now)
        state.last_heartbeat = isoformat(now)

        launch_output_dir = Path(state.output_dir)
        effective_output_dir = Path(state.effective_output_dir)
        launch_output_dir.mkdir(parents=True, exist_ok=True)
        effective_output_dir.mkdir(parents=True, exist_ok=True)

        log_path = self.logs_dir / f"{run.id}.attempt-{state.attempt_count}.log"
        command = self._build_command(run, launch_output_dir)
        env = os.environ.copy()
        env.update(self.suite.env)
        env.update(run.env)

        attempt_state = AttemptState(
            attempt=state.attempt_count,
            status=RunStatus.RUNNING,
            started_at=isoformat(now),
            pid=None,
            command=command,
            log_path=str(log_path),
        )
        state.latest_log_path = str(log_path)
        state.attempts.append(attempt_state)

        log_handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=str(run.cwd or self.suite.working_dir or Path.cwd()),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        attempt_state.pid = process.pid

        return ActiveRun(
            spec=run,
            state=state,
            attempt_state=attempt_state,
            process=process,
            log_handle=log_handle,
            started_at=now,
            started_monotonic=time.monotonic(),
            timeout_seconds=run.timeout_seconds or self.suite.default_timeout_seconds,
        )

    def _finalize_attempt(self, active: ActiveRun, exit_code: int) -> float | None:
        active.log_handle.flush()
        active.log_handle.close()

        finished_at = utc_now()
        active.state.last_heartbeat = isoformat(finished_at)
        active.attempt_state.ended_at = isoformat(finished_at)
        active.attempt_state.duration_seconds = round(
            time.monotonic() - active.started_monotonic, 3
        )
        active.attempt_state.exit_code = exit_code
        active.state.duration_seconds = round(
            (
                finished_at
                - datetime.fromisoformat(active.state.started_at)
            ).total_seconds(),
            3,
        )
        active.attempt_state.used_checkpoint = self._checkpoint_present(
            Path(active.state.effective_output_dir)
        )

        if exit_code == 0:
            tail = self._read_log_tail(Path(active.attempt_state.log_path or ""))
            fatal_pattern = self._matched_pattern(
                tail, self.suite.retry_policy.fatal_patterns
            )
            if fatal_pattern is not None:
                reason = self._failure_reason(
                    f"{fatal_pattern} (detected with exit code 0)", tail
                )
                active.attempt_state.status = RunStatus.FAILED
                active.attempt_state.failure_category = FailureCategory.FATAL
                active.attempt_state.failure_reason = reason
                active.state.status = RunStatus.FAILED
                active.state.failure_category = FailureCategory.FATAL
                active.state.failure_reason = reason
                active.state.ended_at = isoformat(finished_at)
                self._terminal_failure_seen = True
                return None

            active.attempt_state.status = RunStatus.COMPLETED
            active.state.status = RunStatus.COMPLETED
            active.state.ended_at = isoformat(finished_at)
            active.state.failure_category = None
            active.state.failure_reason = None
            active.state.runtime_stats = self._load_runtime_stats(
                Path(active.state.effective_output_dir)
            )
            return None

        category, reason = self._classify_failure(active, exit_code)
        active.attempt_state.status = RunStatus.FAILED
        active.attempt_state.failure_category = category
        active.attempt_state.failure_reason = reason
        active.state.failure_category = category
        active.state.failure_reason = reason

        if self._should_retry(active.spec, category, active.state.attempt_count):
            active.attempt_state.retry_planned = True
            active.state.status = RunStatus.RETRYING
            return active.spec.retry_delay_seconds or self.suite.retry_policy.delay_seconds

        active.state.status = RunStatus.FAILED
        active.state.ended_at = isoformat(finished_at)
        self._terminal_failure_seen = True
        return None

    def _timed_out(self, active: ActiveRun) -> bool:
        timeout = active.timeout_seconds
        if timeout is None:
            return False
        return (time.monotonic() - active.started_monotonic) > timeout

    def _terminate_process(self, active: ActiveRun) -> None:
        if active.process.poll() is not None:
            return
        active.process.terminate()
        try:
            active.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            active.process.kill()

    def _classify_failure(
        self, active: ActiveRun, exit_code: int
    ) -> tuple[FailureCategory, str]:
        if active.timeout_seconds is not None and (
            time.monotonic() - active.started_monotonic
        ) > active.timeout_seconds:
            return (
                FailureCategory.TIMEOUT,
                f"Run exceeded timeout of {active.timeout_seconds} seconds.",
            )

        tail = self._read_log_tail(Path(active.attempt_state.log_path or ""))
        normalized_tail = tail.lower()

        for pattern in self.suite.retry_policy.fatal_patterns:
            if pattern.lower() in normalized_tail:
                return FailureCategory.FATAL, self._failure_reason(pattern, tail)

        for pattern in self.suite.retry_policy.transient_patterns:
            if pattern.lower() in normalized_tail:
                return FailureCategory.TRANSIENT, self._failure_reason(pattern, tail)

        if exit_code == 2:
            return FailureCategory.FATAL, self._failure_reason("exit code 2", tail)

        if exit_code in {130, 137, 143}:
            return FailureCategory.TRANSIENT, self._failure_reason(
                f"exit code {exit_code}", tail
            )

        return FailureCategory.UNKNOWN, self._failure_reason(
            f"exit code {exit_code}", tail
        )

    def _failure_reason(self, source: str, tail: str) -> str:
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        excerpt = lines[-1] if lines else "No log output captured."
        return f"Matched {source}: {excerpt}"

    def _matched_pattern(self, tail: str, patterns: list[str]) -> str | None:
        normalized_tail = tail.lower()
        for pattern in patterns:
            if pattern.lower() in normalized_tail:
                return pattern
        return None

    def _should_retry(
        self,
        run: RegressionRunConfig,
        category: FailureCategory,
        attempt_count: int,
    ) -> bool:
        max_retries = (
            run.max_retries
            if run.max_retries is not None
            else self.suite.retry_policy.max_retries
        )
        if attempt_count > max_retries:
            return False
        if category in {FailureCategory.TRANSIENT, FailureCategory.TIMEOUT}:
            return True
        if category == FailureCategory.UNKNOWN:
            return self.suite.retry_policy.retry_unknown_failures
        return False

    def _checkpoint_present(self, effective_output_dir: Path) -> bool:
        checkpoint_dir = effective_output_dir / "checkpoints"
        return checkpoint_dir.exists()

    def _load_runtime_stats(self, effective_output_dir: Path) -> dict[str, Any] | None:
        runtime_log = effective_output_dir / RUNTIME_LOG_FILENAME
        if not runtime_log.exists():
            return None
        try:
            return json.loads(runtime_log.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _build_command(
        self, run: RegressionRunConfig, launch_output_dir: Path
    ) -> list[str]:
        template_values = {
            "model": run.model or "",
            "config": str(run.config) if run.config is not None else "",
            "output_dir": str(launch_output_dir),
            "run_id": run.id,
            "suite_output_root": str(self.output_root),
        }

        if run.command is not None:
            return [part.format(**template_values) for part in run.command]

        assert run.model is not None
        assert run.config is not None

        command = [
            self.suite.python_executable,
            "-m",
            "GenAIQuant",
            "--model",
            run.model,
            "--config",
            str(run.config),
            "--output-dir",
            str(launch_output_dir),
        ]

        if run.skip_evaluation:
            command.append("--skip-evaluation")
        if run.skip_quantization:
            command.append("--skip-quantization")
        if run.evaluate_fp:
            command.append("--evaluate-fp")
        if run.observatory:
            command.append("--observatory")
        if run.device:
            command.extend(["--device", run.device])
        if run.device_map:
            command.extend(["--device-map", run.device_map])
        if run.limit is not None:
            command.extend(["--limit", str(run.limit)])
        command.extend(run.extra_args)
        return command

    def _get_launch_output_dir(self, run: RegressionRunConfig) -> Path:
        if run.output_dir is not None:
            if run.output_dir.is_absolute():
                return run.output_dir
            return (self.output_root / run.output_dir).resolve()
        return (self.output_root / "artifacts" / run.id).resolve()

    def _get_effective_output_dir(
        self, run: RegressionRunConfig, launch_output_dir: Path
    ) -> Path:
        if run.model is None:
            return launch_output_dir
        return launch_output_dir / normalize_model_id(run.model)

    def _get_run_spec(self, run_id: str) -> RegressionRunConfig:
        for run in self.suite.runs:
            if run.id == run_id:
                return run
        raise KeyError(f"Unknown run id: {run_id}")

    def _read_log_tail(self, path: Path, max_bytes: int = 16384) -> str:
        if not path.exists():
            return ""
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            data = handle.read()
        return data.decode("utf-8", errors="replace")

    def _persist_state(self) -> None:
        payload = {
            "suite_name": self.suite.suite_name,
            "started_at": isoformat(self._state_started_at),
            "ended_at": isoformat(self._state_ended_at),
            "summary": self._build_summary(),
            "runs": {
                run_id: self._serialize_run_state(state)
                for run_id, state in sorted(self._states.items())
            },
        }
        temp_path = self.state_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(self.state_path)

    def _build_summary(self) -> dict[str, int]:
        statuses = [state.status for state in self._states.values()]
        return {
            "queued": statuses.count(RunStatus.QUEUED),
            "running": statuses.count(RunStatus.RUNNING),
            "retrying": statuses.count(RunStatus.RETRYING),
            "completed": statuses.count(RunStatus.COMPLETED),
            "failed": statuses.count(RunStatus.FAILED),
            "total": len(statuses),
        }

    def _serialize_run_state(self, state: RunState) -> dict[str, Any]:
        payload = asdict(state)
        payload["attempts"] = [asdict(attempt) for attempt in state.attempts]
        return payload

    def _has_failures(self) -> bool:
        return any(
            state.status == RunStatus.FAILED for state in self._states.values()
        )
