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

from dataclasses import dataclass, field


@dataclass
class TensorStats:
    """Statistics for a single tensor (weight or activation)."""

    name: str
    shape: list[int]
    dtype: str
    num_elements: int

    mean: float
    std: float
    min: float
    max: float
    abs_mean: float

    l1_norm: float
    l2_norm: float

    sparsity: float  # fraction of values with abs < 1e-6

    percentiles: dict[str, float] = field(default_factory=dict)
    histogram_counts: list[float] = field(default_factory=list)
    histogram_edges: list[float] = field(default_factory=list)


@dataclass
class QuantizationError:
    """Quantization error metrics for a single layer."""

    name: str
    n_bits: int
    group_size: int | None
    target: str  # "weight" or "activation"

    mse: float
    rmse: float
    mae: float
    snr_db: float
    cosine_similarity: float
    max_abs_error: float

    sparsity_original: float
    sparsity_quantized: float

    kl_divergence: float  # KL(original || quantized) on histogram distributions
    error_concentration_top1pct: float  # fraction of total MSE from top 1% elements


@dataclass
class LayerComparison:
    """Pairwise comparison metrics between two models for a single layer."""

    name: str
    l2_distance: float
    cosine_similarity: float
    relative_change: float  # ||a - b|| / ||a||
    kl_divergence: float  # KL(a_distribution || b_distribution)
    mae: float


@dataclass
class ObservatoryReport:
    """Full observatory analysis report."""

    model_id: str
    timestamp: str
    stage: str = ""  # Pipeline stage label (e.g. "after_ptq", "standalone")
    weight_stats: list[TensorStats] = field(default_factory=list)
    activation_stats: list[TensorStats] = field(default_factory=list)
    input_activation_stats: list[TensorStats] = field(default_factory=list)
    quantization_errors: list[QuantizationError] = field(default_factory=list)
    comparisons: list[LayerComparison] = field(default_factory=list)
