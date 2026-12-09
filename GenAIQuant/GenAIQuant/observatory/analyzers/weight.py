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

from typing import TYPE_CHECKING

from tqdm import tqdm

from GenAIQuant.logger import logger

from ..metrics import TensorStats
from .base import BaseAnalyzer

if TYPE_CHECKING:
    from GenAIQuant.model_preparer.model import Model

    from ..config import ObservatoryConfig


class WeightAnalyzer(BaseAnalyzer):
    """Analyzes weight distributions for all Linear layers in a model."""

    def __init__(self, config: ObservatoryConfig):
        super().__init__(config)

    def analyze(self, model: Model) -> list[TensorStats]:
        logger.info("Observatory: analyzing weight distributions")

        stats: list[TensorStats] = []
        modules = [
            (name, mod)
            for name, mod in model.model.named_modules()
            if self._should_analyze(mod)
            and hasattr(mod, "weight")
            and mod.weight is not None
        ]

        for name, module in tqdm(modules, desc="Weight analysis"):
            stats.append(self._compute_stats(name, module.weight.data))

        logger.info("Observatory: analyzed weights for %d layers", len(stats))
        return stats
