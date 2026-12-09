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
import random
import re
from typing import Any

import torch

from GenAIQuant.checkpointing import CheckpointManager
from GenAIQuant.logger import logger


def fingerprint_config(config) -> str:
    # Keep a public utility alias without widening GenAIQuant.checkpointing API.
    return CheckpointManager._fingerprint_config(config)


def should_checkpoint_resume(manager: CheckpointManager, stage: str) -> bool:
    # Prefer a public API when available; fall back for manager versions that only
    # expose a private resume helper.
    public = getattr(manager, "should_checkpoint_resume", None)
    if callable(public):
        return bool(public(stage))
    private = getattr(manager, "_should_resume_stage", None)
    if callable(private):
        return bool(private(stage))
    return bool(
        manager.enabled
        and manager.resume
        and manager.get_latest_checkpoint_path(stage) is not None
    )


def is_stage_completed(manager: CheckpointManager, stage: str) -> bool:
    # Read persisted state so cleanup decisions use the same source of truth as
    # resume logic across processes.
    try:
        content: Any = json.loads(manager.state_path.read_text(encoding="utf-8"))
    except (AttributeError, OSError, json.JSONDecodeError):
        return False
    stages = content.get("stages")
    if not isinstance(stages, dict):
        return False
    payload = stages.get(stage)
    if not isinstance(payload, dict):
        return False
    return payload.get("status") == "completed"


def sanitize_checkpoint_component(value: str) -> str:
    # Normalize free-form identifiers into portable path components.
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value)


def capture_rng_state(device_obj: torch.device) -> dict[str, object]:
    # Persist all RNG streams that influence per-step updates.
    state: dict[str, object] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    state["cuda"] = (
        torch.cuda.get_rng_state_all() if device_obj.type == "cuda" else None
    )
    return state


def restore_rng_state(
    state: dict[str, object] | None,
    device_obj: torch.device,
    *,
    warning_prefix: str = "",
) -> None:
    # Keep restore best-effort; incompatible RNG payloads should not crash resume.
    if not state:
        return
    prefix = f"{warning_prefix}: " if warning_prefix else ""
    python_state = state.get("python")
    if python_state is not None:
        try:
            random.setstate(python_state)
        except Exception:
            logger.warning(
                "%sfailed to restore Python RNG state from checkpoint.", prefix
            )
    torch_state = state.get("torch")
    if isinstance(torch_state, torch.Tensor):
        torch.set_rng_state(torch_state)
    cuda_state = state.get("cuda")
    if device_obj.type == "cuda" and cuda_state is not None:
        try:
            torch.cuda.set_rng_state_all(cuda_state)
        except Exception:
            logger.warning(
                "%sfailed to restore CUDA RNG state from checkpoint.", prefix
            )


__all__ = [
    "CheckpointManager",
    "fingerprint_config",
    "should_checkpoint_resume",
    "is_stage_completed",
    "sanitize_checkpoint_component",
    "capture_rng_state",
    "restore_rng_state",
]
