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
from torch import nn

if TYPE_CHECKING:
    from ..config import ObservatoryConfig
    from ..metrics import TensorStats


# Module types that receive QDQ hooks in the quantization pipeline.
# Mirrors QDQ_CLASSES from GenAIQuant.evaluation.qdq but avoids importing
# at module level to prevent heavy transitive imports.
_QDQ_MODULE_TYPES: tuple[type, ...] = (nn.Linear, nn.Embedding, nn.Conv3d)


def _get_qdq_module_types() -> tuple[type, ...]:
    """Return the full set of module types that get QDQ hooks.

    Lazily includes activation classes from transformers to avoid import-time
    dependency on transformers.
    """
    try:
        from transformers.activations import ACT2CLS

        act_classes = tuple(
            x[0] if isinstance(x, tuple) else x for x in ACT2CLS.values()
        )
        return (*_QDQ_MODULE_TYPES, *act_classes)
    except ImportError:
        return _QDQ_MODULE_TYPES


class BaseAnalyzer:
    """Base class for all observatory analyzers."""

    def __init__(self, config: ObservatoryConfig):
        self.config = config
        self._qdq_types: tuple[type, ...] | None = None

    def _compute_stats(self, name: str, tensor: torch.Tensor) -> TensorStats:
        """Compute standard statistics for a tensor."""
        from ..metrics import TensorStats

        # Move to CPU to avoid GPU memory pressure and torch.quantile size limits
        flat = tensor.detach().float().cpu().flatten()

        # Percentiles - subsample if tensor is too large for torch.quantile
        MAX_QUANTILE_ELEMS = 2**24  # ~16M elements
        if flat.numel() > MAX_QUANTILE_ELEMS:
            indices = torch.randperm(flat.numel())[:MAX_QUANTILE_ELEMS]
            sample = flat[indices]
        else:
            sample = flat
        q_values = torch.tensor(
            [p / 100.0 for p in self.config.percentiles],
            dtype=torch.float64,
        )
        pct_results = torch.quantile(sample.double(), q_values).float()
        percentiles = {
            f"p{p:.1f}": float(v) for p, v in zip(self.config.percentiles, pct_results)
        }

        # Histogram
        hist_counts = torch.histc(flat, bins=self.config.histogram_bins)
        bin_min, bin_max = float(flat.min()), float(flat.max())
        bin_width = (
            (bin_max - bin_min) / self.config.histogram_bins
            if bin_max > bin_min
            else 1.0
        )
        hist_edges = [
            bin_min + i * bin_width for i in range(self.config.histogram_bins + 1)
        ]

        return TensorStats(
            name=name,
            shape=list(tensor.shape),
            dtype=str(tensor.dtype),
            num_elements=tensor.numel(),
            mean=float(flat.mean()),
            std=float(flat.std()),
            min=float(flat.min()),
            max=float(flat.max()),
            abs_mean=float(flat.abs().mean()),
            l1_norm=float(flat.norm(p=1)),
            l2_norm=float(flat.norm(p=2)),
            sparsity=float((flat.abs() < 1e-6).float().mean()),
            percentiles=percentiles,
            histogram_counts=[float(c) for c in hist_counts],
            histogram_edges=hist_edges,
        )

    def _should_analyze(self, module: nn.Module) -> bool:
        """Check if a module should be analyzed.

        Covers all module types that receive QDQ hooks in the quantization
        pipeline: nn.Linear, nn.Embedding, nn.Conv3d, and transformer
        activation functions.
        """
        if self._qdq_types is None:
            self._qdq_types = _get_qdq_module_types()
        return isinstance(module, self._qdq_types)

    @staticmethod
    def _should_analyze_linear_only(module: nn.Module) -> bool:
        """Check if a module is nn.Linear (for weight-specific analysis)."""
        return isinstance(module, nn.Linear)

    @staticmethod
    def compute_kl_divergence(
        a: torch.Tensor, b: torch.Tensor, n_bins: int = 256
    ) -> float:
        """Compute KL divergence between histogram distributions of two tensors.

        Uses shared bin edges and adds small epsilon to avoid log(0).
        KL(a || b) = sum(p_a * log(p_a / p_b))
        """
        a_flat = a.float().flatten()
        b_flat = b.float().flatten()

        lo = min(float(a_flat.min()), float(b_flat.min()))
        hi = max(float(a_flat.max()), float(b_flat.max()))

        if hi <= lo:
            return 0.0

        hist_a = torch.histc(a_flat, bins=n_bins, min=lo, max=hi)
        hist_b = torch.histc(b_flat, bins=n_bins, min=lo, max=hi)

        # Normalize to probability distributions
        eps = 1e-10
        p = hist_a / hist_a.sum() + eps
        q = hist_b / hist_b.sum() + eps

        # Renormalize after adding eps
        p = p / p.sum()
        q = q / q.sum()

        kl = float((p * (p / q).log()).sum())
        return max(kl, 0.0)  # Clamp numerical noise

    @staticmethod
    def compute_error_concentration(
        original: torch.Tensor, quantized: torch.Tensor, top_fraction: float = 0.01
    ) -> float:
        """Compute what fraction of total squared error comes from the top elements.

        High concentration means outliers dominate the error (rotation/clipping
        would help). Low concentration means error is spread uniformly (need
        more bits).
        """
        sq_err = (original.float() - quantized.float()).flatten() ** 2
        total = float(sq_err.sum())
        if total < 1e-30:
            return 0.0

        k = max(1, int(sq_err.numel() * top_fraction))
        topk_sum = float(sq_err.topk(k).values.sum())
        return topk_sum / total
