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

from typing import Callable, Optional

import torch
from torch import nn

from GenAIQuant.logger import logger

from .block_reconstruct import run_block_reconstruction
from .config import Stage1AdaRoundConfig


def run_stage1_adaround(
    *,
    visual_tower: nn.Module,
    teacher_visual_tower: nn.Module,
    blocks_attr: str,
    teacher_calls: list[tuple[tuple, dict]],
    config: Stage1AdaRoundConfig,
    device: torch.device,
    forward_fn: Optional[Callable] = None,  # noqa: ARG001 - retained for API stability
) -> None:
    """Run block-wise reconstruction on every block of ``visual_tower``.

    Args:
        visual_tower: student visual tower (modified in place).
        teacher_visual_tower: frozen BF16 reference tower.
        blocks_attr: attribute holding the ``ModuleList`` of ViT blocks
            (``"blocks"`` for Qwen3-VL ``model.visual``).
        teacher_calls: ``(args, kwargs)`` pairs that drive the teacher tower.
        config: :class:`Stage1AdaRoundConfig` (carries ``weight_mode``).
        device: training device.
    """
    if not config.enabled:
        logger.info("vlm_distillation.stage1: disabled, skipping")
        return

    student_blocks: nn.ModuleList = getattr(visual_tower, blocks_attr)
    teacher_blocks: nn.ModuleList = getattr(teacher_visual_tower, blocks_attr)

    logger.info(
        "vlm_distillation.stage1: visual-tower block reconstruction (weight_mode=%s)",
        getattr(config, "weight_mode", "adaround"),
    )
    run_block_reconstruction(
        student_blocks=student_blocks,
        teacher_blocks=teacher_blocks,
        teacher_root=teacher_visual_tower,
        teacher_calls=teacher_calls,
        config=config,
        device=device,
    )
