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

import torch
import torch.nn.functional as F
from tqdm import tqdm

from GenAIQuant.logger import logger

from ..metrics import LayerComparison
from .base import BaseAnalyzer

if TYPE_CHECKING:
    from GenAIQuant.model_preparer.model import Model

    from ..config import ObservatoryConfig


class ComparisonAnalyzer(BaseAnalyzer):
    """Compares two models layer-by-layer on weight tensors."""

    def __init__(self, config: ObservatoryConfig):
        super().__init__(config)

    def analyze(self, model_a: Model, model_b: Model) -> list[LayerComparison]:
        logger.info(
            "Observatory: comparing %s vs %s", model_a.model_id, model_b.model_id
        )

        modules_b = {
            name: mod
            for name, mod in model_b.model.named_modules()
            if self._should_analyze(mod)
            and hasattr(mod, "weight")
            and mod.weight is not None
        }

        comparisons: list[LayerComparison] = []
        modules_a = [
            (name, mod)
            for name, mod in model_a.model.named_modules()
            if self._should_analyze(mod)
            and hasattr(mod, "weight")
            and mod.weight is not None
        ]

        for name, mod_a in tqdm(modules_a, desc="Model comparison"):
            mod_b = modules_b.get(name)
            if mod_b is None:
                continue
            comparisons.append(
                self._compare(name, mod_a.weight.data, mod_b.weight.data)
            )

        logger.info("Observatory: compared %d layers", len(comparisons))
        return comparisons

    def _compare(self, name: str, a: torch.Tensor, b: torch.Tensor) -> LayerComparison:
        a_f = a.float().flatten()
        b_f = b.float().flatten()
        diff = a_f - b_f

        l2_dist = float(diff.norm(p=2))
        a_norm = float(a_f.norm(p=2))
        relative = l2_dist / max(a_norm, 1e-30)

        cos_sim = float(F.cosine_similarity(a_f.unsqueeze(0), b_f.unsqueeze(0)))
        kl_div = self.compute_kl_divergence(a, b, n_bins=self.config.histogram_bins)
        mae = float(diff.abs().mean())

        return LayerComparison(
            name=name,
            l2_distance=l2_dist,
            cosine_similarity=cos_sim,
            relative_change=relative,
            kl_divergence=kl_div,
            mae=mae,
        )
