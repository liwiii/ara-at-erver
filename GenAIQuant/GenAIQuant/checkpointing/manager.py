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

"""Checkpoint manager for long-running algorithm pipelines.

This module provides a light-weight checkpoint manager that:
- Tracks per-stage progress in `run_state.json`.
- Stores one latest checkpoint per stage (older ones are removed).
- Supports safe resume with config + checkpoint fingerprint validation.

Stages are caller-defined identifiers.
Checkpoint payloads are written via `torch.save` so model/optimizer state can be
restored consistently.

Example:
    from pathlib import Path
    from GenAIQuant.checkpointing import CheckpointManager
    from GenAIQuant.checkpointing.manager import StageStatus

    manager = CheckpointManager(
        root=Path("runs/exp_01/checkpoints"),
        algorithm="quarot",
        config=cfg,
        enabled=True,
        resume=True,
    )

    state = manager.load_latest_checkpoint("train") or {"step": 0}

    # ... training loop ...
    manager.save_checkpoint(
        stage="train",
        filename="ckpt_step_100.pt",
        payload={"model": model.state_dict(), "optimizer": optimizer.state_dict()},
        progress={"step": 100},
    )

    # Mark completion explicitly (optional).
    manager.save_checkpoint(
        stage="train",
        filename="ckpt_final.pt",
        payload={"model": model.state_dict(), "optimizer": optimizer.state_dict()},
        status=StageStatus.COMPLETED,
        progress={"step": 1000},
    )

    # Or record a checkpoint created externally.
    manager.record_external_checkpoint(
        stage="eval",
        path=Path("runs/exp_01/checkpoints/eval/metrics.pt"),
        progress={"samples": 500},
    )
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import is_main_process


class StageStatus(StrEnum):
    """Enumeration of stage lifecycle states stored in run_state.json."""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass
class StageState:
    """Structured state for a single stage entry in run_state.json."""

    status: StageStatus = StageStatus.NOT_STARTED
    latest_checkpoint_path: str | None = None
    latest_checkpoint_hash: str | None = None
    completed_artifact_path: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StageState":
        """Hydrate a StageState from a JSON-friendly mapping."""
        status = payload.get("status", StageStatus.NOT_STARTED.value)
        try:
            status_enum = StageStatus(status)
        except (TypeError, ValueError):
            status_enum = StageStatus.NOT_STARTED
        return cls(
            status=status_enum,
            latest_checkpoint_path=payload.get("latest_checkpoint_path"),
            latest_checkpoint_hash=payload.get("latest_checkpoint_hash"),
            completed_artifact_path=payload.get("completed_artifact_path"),
            progress=payload.get("progress") or {},
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly mapping."""
        return {
            "status": self.status.value,
            "latest_checkpoint_path": self.latest_checkpoint_path,
            "latest_checkpoint_hash": self.latest_checkpoint_hash,
            "completed_artifact_path": self.completed_artifact_path,
            "progress": self.progress,
        }


class CheckpointManager:
    """
    Generic checkpoint manager for long-running algorithms.

    - It stores a JSON run_state to track stage status and latest checkpoint paths,
    and writes payloads via torch.save so models/optimizers can be restored.
    - Stage names are caller-defined identifiers.
    """

    RUN_STATE_FILENAME = "run_state.json"

    def __init__(
        self,
        root: Path,
        *,
        algorithm: str,
        config: Any | None = None,
        config_fingerprint: str | None = None,
        enabled: bool,
        resume: bool,
    ) -> None:
        """Initialize a checkpoint manager scoped to a run root.

        Args:
            root: Directory that stores checkpoint files and run_state.json.
            algorithm: Algorithm name stored in the run state.
            config: Run config object or mapping used to generate a fingerprint.
            config_fingerprint: Optional precomputed fingerprint to validate compatibility.
            enabled: Whether checkpointing is enabled for this run.
            resume: Whether loading checkpoints for resume is allowed.

        Returns:
            None.
        """
        if config_fingerprint is None:
            if config is None:
                raise ValueError("Provide either config or config_fingerprint.")
            config_fingerprint = self._fingerprint_config(config)

        self.root = Path(root)
        self.algorithm = algorithm
        self.config_fingerprint = config_fingerprint
        self.enabled = bool(enabled)
        self.resume = bool(resume)
        self.state_path = self.root / self.RUN_STATE_FILENAME
        self._state = self._load_state() if self.enabled else self._default_state()
        self.state = self._state

    @staticmethod
    def _fingerprint_config(config: Any) -> str:
        """Return a stable hash of a run config for checkpoint compatibility checks.

        Args:
            config: Run configuration object or mapping.

        Returns:
            Hex-encoded SHA256 fingerprint for the config payload.
        """
        try:
            payload = config.model_dump()
        except AttributeError:
            payload = config
        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _default_state(self) -> dict[str, Any]:
        """Build the baseline run_state payload for a new run."""
        return {
            "algorithm": self.algorithm,
            "config_fingerprint": self.config_fingerprint,
            "stages": {},
        }

    def _hydrate_state(self, content: dict[str, Any]) -> dict[str, Any]:
        """Convert raw JSON data into internal StageState objects."""
        stages = content.get("stages", {})
        hydrated = {
            name: StageState.from_dict(payload)
            for name, payload in stages.items()
            if isinstance(payload, dict)
        }
        return {
            "algorithm": self.algorithm,
            "config_fingerprint": self.config_fingerprint,
            "stages": hydrated,
        }

    def _load_state(self) -> dict[str, Any]:
        """Load the persisted run_state.json, if compatible with this run."""
        if not self.state_path.exists():
            return self._default_state()
        try:
            content = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Checkpoint state unreadable: %s", exc)
            return self._default_state()
        if content.get("config_fingerprint") != self.config_fingerprint:
            logger.warning(
                "Checkpoint fingerprint mismatch; ignoring prior state in %s",
                self.state_path,
            )
            return self._default_state()
        return self._hydrate_state(content)

    def _ensure_stage(self, stage: str) -> StageState:
        """Ensure a stage entry exists and return its state."""
        stages = self._state.setdefault("stages", {})
        if stage not in stages:
            stages[stage] = StageState()
        elif isinstance(stages[stage], dict):
            stages[stage] = StageState.from_dict(stages[stage])
        return stages[stage]

    def _write_state(self) -> None:
        """Persist run_state.json atomically (tmp + replace)."""
        if not self.enabled or not self._is_checkpoint_writer():
            return
        serialized = self._serialize_state()
        self.root.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_name(
            f"{self.state_path.stem}.{os.getpid()}.tmp"
        )
        tmp_path.write_text(
            json.dumps(serialized, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(self.state_path)

    def _is_checkpoint_writer(self) -> bool:
        """Return True when this process owns checkpoint filesystem writes."""
        return is_main_process()

    def _serialize_state(self) -> dict[str, Any]:
        """Convert internal StageState objects into JSON-ready data."""
        return {
            "algorithm": self.algorithm,
            "config_fingerprint": self.config_fingerprint,
            "stages": {
                name: stage.to_dict()
                for name, stage in self._state.get("stages", {}).items()
                if isinstance(stage, StageState)
            },
        }

    def _hash_file(self, path: Path) -> str:
        """Return a SHA256 hex digest for a file on disk."""
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _hash_directory(self, path: Path) -> str:
        """Return a SHA256 hex digest for a directory by hashing file metadata."""
        hasher = hashlib.sha256()
        for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
            try:
                rel_path = file_path.relative_to(path).as_posix()
                stat = file_path.stat()
            except OSError:
                continue
            meta = f"{rel_path}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
            hasher.update(meta)
        return hasher.hexdigest()

    def _checkpoint_fingerprint_for_path(self, path: Path) -> str:
        """Return a fingerprint bound to config + checkpoint payload."""
        if path.is_dir():
            payload_hash = self._hash_directory(path)
        else:
            payload_hash = self._hash_file(path)
        combined = f"{self.config_fingerprint}:{payload_hash}".encode("utf-8")
        return hashlib.sha256(combined).hexdigest()

    def _coerce_status(self, value: Any) -> StageStatus:
        """Normalize a stored status value into a StageStatus enum."""
        if isinstance(value, StageStatus):
            return value
        try:
            return StageStatus(value)
        except (TypeError, ValueError):
            return StageStatus.NOT_STARTED

    def get_latest_checkpoint_path(self, stage: str) -> Path | None:
        """Return the most recent checkpoint path for a stage.

        Args:
            stage: Stage name to query.

        Returns:
            Path to the latest checkpoint, or None if not recorded or missing on disk.
        """
        path = self._ensure_stage(stage).latest_checkpoint_path
        if not path:
            return None
        candidate = Path(path)
        return candidate if candidate.exists() else None

    def _should_resume_stage(self, stage: str) -> bool:
        """Return True when this stage should resume from a checkpoint.

        Args:
            stage: Stage name to query.

        Returns:
            True if resume is enabled and the stage has progress, else False.
        """
        if not self.enabled or not self.resume:
            return False
        status = self._coerce_status(self._ensure_stage(stage).status)
        if status not in {StageStatus.IN_PROGRESS, StageStatus.COMPLETED}:
            return False
        return self.get_latest_checkpoint_path(stage) is not None

    def mark_stage_in_progress(self, stage: str, progress: dict[str, Any] | None = None) -> None:
        """Mark a stage as started and optionally record progress.

        Args:
            stage: Stage name to update.
            progress: Optional progress payload for the stage.

        Returns:
            None.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return
        entry = self._ensure_stage(stage)
        entry.status = StageStatus.IN_PROGRESS
        if progress is not None:
            entry.progress = progress
        self._write_state()

    def mark_stage_completed(
        self,
        stage: str,
        *,
        artifact_path: Path | None = None,
        progress: dict[str, Any] | None = None,
    ) -> None:
        """Mark a stage as completed and optionally record the final artifact path.

        Args:
            stage: Stage name to update.
            artifact_path: Optional completion artifact path to record.
            progress: Optional progress payload for the stage.

        Returns:
            None.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return
        entry = self._ensure_stage(stage)
        entry.status = StageStatus.COMPLETED
        if artifact_path is not None:
            entry.completed_artifact_path = str(artifact_path)
        if progress is not None:
            entry.progress = progress
        self._write_state()

    def save_checkpoint(
        self,
        stage: str,
        filename: str,
        payload: dict[str, Any],
        *,
        status: StageStatus | None = None,
        progress: dict[str, Any] | None = None,
    ) -> Path | None:
        """Persist a checkpoint and update the stage's latest pointer.

        Args:
            stage: Stage name to update.
            filename: Checkpoint filename to write inside the stage directory.
            payload: Serializable checkpoint payload saved via torch.save.
            status: Optional status to apply (defaults to IN_PROGRESS).
            progress: Optional progress payload for the stage.

        Returns:
            Path to the saved checkpoint, or None if checkpointing is disabled.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return None
        stage_dir = self.root / stage
        stage_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = stage_dir / filename
        entry = self._ensure_stage(stage)
        previous_path = entry.latest_checkpoint_path
        if previous_path:
            self._delete_path(Path(previous_path), ignore_missing=True)

        torch.save(payload, checkpoint_path)
        entry.latest_checkpoint_hash = self._checkpoint_fingerprint_for_path(
            checkpoint_path
        )
        entry.latest_checkpoint_path = str(checkpoint_path)
        if progress is not None:
            entry.progress = progress

        if status is None:
            status = StageStatus.IN_PROGRESS
        if status == StageStatus.COMPLETED:
            entry.status = StageStatus.COMPLETED
        elif self._coerce_status(entry.status) != StageStatus.COMPLETED:
            entry.status = StageStatus.IN_PROGRESS

        self._write_state()
        return checkpoint_path

    def load_latest_checkpoint(self, stage: str) -> dict[str, Any] | None:
        """Load the most recent checkpoint payload for a stage.

        Args:
            stage: Stage name to query.

        Returns:
            Checkpoint payload dict, or None if unavailable.
        """
        if not self._should_resume_stage(stage):
            return None
        path = self.get_latest_checkpoint_path(stage)
        if path is None:
            return None
        if path.is_dir():
            logger.warning(
                "Checkpoint path %s is a directory; skipping torch.load.", path
            )
            return None
        entry = self._ensure_stage(stage)
        expected_hash = entry.latest_checkpoint_hash
        if expected_hash:
            try:
                actual_hash = self._checkpoint_fingerprint_for_path(path)
            except OSError as exc:
                logger.warning("Failed to hash checkpoint %s: %s", path, exc)
                return None
            if actual_hash != expected_hash:
                logger.warning(
                    "Checkpoint fingerprint mismatch for %s; expected %s, got %s",
                    path,
                    expected_hash,
                    actual_hash,
                )
                return None
        else:
            logger.warning(
                "Checkpoint fingerprint missing for %s; skipping corruption check",
                path,
            )
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def record_external_checkpoint(
        self,
        stage: str,
        path: Path,
        *,
        progress: dict[str, Any] | None = None,
    ) -> None:
        """Record a checkpoint created outside of the manager.

        Args:
            stage: Stage name to update.
            path: Path to the externally created checkpoint.
            progress: Optional progress payload for the stage.

        Returns:
            None.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return
        entry = self._ensure_stage(stage)
        previous_path = entry.latest_checkpoint_path
        if previous_path and Path(previous_path) != path:
            self._delete_path(Path(previous_path), ignore_missing=True)
        entry.latest_checkpoint_path = str(path)
        if path.exists():
            entry.latest_checkpoint_hash = self._checkpoint_fingerprint_for_path(path)
        else:
            entry.latest_checkpoint_hash = None
        if progress is not None:
            entry.progress = progress
        if self._coerce_status(entry.status) != StageStatus.COMPLETED:
            entry.status = StageStatus.IN_PROGRESS
        self._write_state()

    def clear_stage_checkpoint(self, stage: str) -> None:
        """Delete the latest checkpoint for a stage and clear its pointer.

        Args:
            stage: Stage name to clear.

        Returns:
            None.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return
        entry = self._ensure_stage(stage)
        latest = entry.latest_checkpoint_path
        if latest:
            self._delete_path(Path(latest), ignore_missing=True)
        entry.latest_checkpoint_path = None
        entry.latest_checkpoint_hash = None
        self._write_state()

    def cleanup_root(self) -> None:
        """Remove the entire checkpoint root directory.

        Returns:
            None.
        """
        if not self.enabled or not self._is_checkpoint_writer():
            return
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def _delete_path(self, path: Path, *, ignore_missing: bool = False) -> None:
        """Delete a file or directory with best-effort error handling."""
        if not path.exists():
            if ignore_missing:
                return
            return
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            logger.warning("Failed to delete checkpoint path %s: %s", path, exc)
