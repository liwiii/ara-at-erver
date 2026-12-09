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

from copy import deepcopy
from typing import TYPE_CHECKING

import torch

from GenAIQuant.logger import logger

from .block_reconstruct import run_block_reconstruction
from .config import Stage1AdaRoundConfig
from .vlm_distillation import _build_teacher_visual_calls

if TYPE_CHECKING:
    from GenAIQuant.interfaces import ModuleInterface


def _visual_tower(root: torch.nn.Module) -> torch.nn.Module:
    return root.visual if hasattr(root, "visual") else root.model.visual


def run_vision_block_ap(
    *,
    interface: "ModuleInterface",
    processor,
    config: Stage1AdaRoundConfig,
    device: torch.device,
) -> None:
    """Block-AP the visual tower of ``interface.model`` in place.

    Args:
        interface: the pipeline interface (its ``model.model`` is the HF VLM).
        processor: HF processor (drives the image calibration set).
        config: a :class:`Stage1AdaRoundConfig` (``weight_mode``, ``quant``,
            ``iterations_per_block``, ``asymmetric_clipping``, ...).
        device: training device.
    """
    if not config.enabled:
        logger.info("vision_block_ap: disabled, skipping")
        return

    student = interface.model.model
    student.to(device)
    student_visual = _visual_tower(student)

    # Frozen FP reference: deepcopy the (small) visual tower only.
    teacher_visual = deepcopy(student_visual)
    for p in teacher_visual.parameters():
        p.requires_grad = False
    teacher_visual.eval().to(device)

    teacher_calls = _build_teacher_visual_calls(
        teacher_model=student,
        processor=processor,
        dataset_name=config.dataset_name,
        num_samples=config.calibration_size,
        device=device,
    )
    if not teacher_calls:
        logger.warning("vision_block_ap: no calibration images extracted; skipping")
        return

    logger.info(
        "vision_block_ap: reconstructing %d ViT blocks (weight_mode=%s)",
        len(student_visual.blocks),
        getattr(config, "weight_mode", "adaround"),
    )
    run_block_reconstruction(
        student_blocks=student_visual.blocks,
        teacher_blocks=teacher_visual.blocks,
        teacher_root=teacher_visual,
        teacher_calls=teacher_calls,
        config=config,
        device=device,
    )

    del teacher_visual
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("vision_block_ap: done")
