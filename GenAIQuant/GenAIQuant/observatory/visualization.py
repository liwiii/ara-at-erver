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

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from GenAIQuant.logger import logger

if TYPE_CHECKING:
    from .metrics import (
        LayerComparison,
        ObservatoryReport,
        QuantizationError,
        TensorStats,
    )


def _extract_layer_number(name: str) -> int:
    match = re.search(r"layers\.(\d+)\.", name)
    return int(match.group(1)) if match else -1


def _extract_layer_type(name: str) -> str:
    """Extract the terminal component type (e.g. q_proj, down_proj)."""
    parts = name.rsplit(".", 1)
    return parts[-1] if len(parts) > 1 else name


def generate_pdf(report: ObservatoryReport, path: Path) -> None:
    """Generate a multi-page PDF with observatory analysis plots."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        logger.warning("Observatory: matplotlib not available, skipping PDF generation")
        return

    os.makedirs(path.parent, exist_ok=True)

    with PdfPages(str(path)) as pdf:
        if report.weight_stats:
            _plot_tensor_stats_heatmap(report.weight_stats, "Weight", pdf, plt)
            _plot_tensor_histograms(report.weight_stats, "Weight", pdf, plt)

        if report.activation_stats:
            _plot_tensor_stats_heatmap(
                report.activation_stats, "Activation (Output)", pdf, plt
            )

        if report.input_activation_stats:
            _plot_tensor_stats_heatmap(
                report.input_activation_stats, "Activation (Input)", pdf, plt
            )

        if report.quantization_errors:
            weight_errors = [
                e for e in report.quantization_errors if e.target == "weight"
            ]
            act_errors = [
                e for e in report.quantization_errors if e.target == "activation"
            ]

            if weight_errors:
                _plot_quantization_metrics(
                    weight_errors, "Weight Quantization", pdf, plt
                )
            if act_errors:
                _plot_quantization_metrics(
                    act_errors, "Activation Quantization", pdf, plt
                )

            if report.quantization_errors:
                _plot_kl_and_concentration(report.quantization_errors, pdf, plt)

        if report.comparisons:
            _plot_comparison_metrics(report.comparisons, pdf, plt)

    logger.info("Observatory: PDF report saved to %s", path)


def _plot_tensor_stats_heatmap(
    stats: list[TensorStats], title_prefix: str, pdf, plt
) -> None:
    """Heatmap of key scalar metrics across layers."""
    # Group by layer type
    by_type: dict[str, list[TensorStats]] = defaultdict(list)
    for s in stats:
        lt = _extract_layer_type(s.name)
        by_type[lt].append(s)

    # Sort each group by layer number
    for lt in by_type:
        by_type[lt].sort(key=lambda s: _extract_layer_number(s.name))

    layer_types = sorted(by_type.keys())
    metrics = ["min", "max", "mean", "std", "abs_mean", "l2_norm", "sparsity"]

    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 3 * len(metrics)))
    fig.suptitle(
        f"{title_prefix} Statistics Across Layers", fontsize=14, fontweight="bold"
    )

    if len(metrics) == 1:
        axes = [axes]

    for ax, metric_name in zip(axes, metrics):
        for lt in layer_types:
            layer_nums = [_extract_layer_number(s.name) for s in by_type[lt]]
            values = [getattr(s, metric_name) for s in by_type[lt]]
            ax.plot(
                layer_nums,
                values,
                marker=".",
                markersize=3,
                linewidth=1,
                label=lt,
                alpha=0.8,
            )

        ax.set_ylabel(metric_name, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper right", ncol=min(len(layer_types), 4))

    axes[-1].set_xlabel("Layer Number", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _plot_tensor_histograms(
    stats: list[TensorStats], title_prefix: str, pdf, plt
) -> None:
    """Grid of histograms for the top outlier layers (by std)."""
    # Pick top 12 layers by std
    sorted_stats = sorted(stats, key=lambda s: s.std, reverse=True)[:12]

    rows, cols = 3, 4
    fig, axes = plt.subplots(rows, cols, figsize=(16, 10))
    fig.suptitle(
        f"{title_prefix} Distributions (Top 12 by Std)", fontsize=14, fontweight="bold"
    )

    for idx, ax in enumerate(axes.flat):
        if idx >= len(sorted_stats):
            ax.set_visible(False)
            continue

        s = sorted_stats[idx]
        if s.histogram_counts and s.histogram_edges:
            edges = np.array(s.histogram_edges)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.bar(
                centers,
                s.histogram_counts,
                width=(edges[1] - edges[0]),
                alpha=0.7,
                color="steelblue",
            )

        short_name = (
            s.name.split(".")[-2] + "." + s.name.split(".")[-1]
            if "." in s.name
            else s.name
        )
        layer_num = _extract_layer_number(s.name)
        ax.set_title(f"L{layer_num} {short_name}", fontsize=8)
        ax.tick_params(labelsize=6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _plot_quantization_metrics(
    errors: list[QuantizationError], title: str, pdf, plt
) -> None:
    """SNR and cosine similarity bar charts by layer."""
    by_type: dict[str, list[QuantizationError]] = defaultdict(list)
    for e in errors:
        lt = _extract_layer_type(e.name)
        by_type[lt].append(e)

    for lt in by_type:
        by_type[lt].sort(key=lambda e: _extract_layer_number(e.name))

    layer_types = sorted(by_type.keys())

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(f"{title} Error Analysis", fontsize=14, fontweight="bold")

    # SNR
    ax = axes[0]
    for lt in layer_types:
        layer_nums = [_extract_layer_number(e.name) for e in by_type[lt]]
        snrs = [e.snr_db for e in by_type[lt]]
        ax.plot(
            layer_nums, snrs, marker=".", markersize=3, linewidth=1, label=lt, alpha=0.8
        )
    ax.set_ylabel("SNR (dB)", fontsize=10)
    ax.set_title("Signal-to-Noise Ratio", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=min(len(layer_types), 4))

    # Cosine Similarity
    ax = axes[1]
    for lt in layer_types:
        layer_nums = [_extract_layer_number(e.name) for e in by_type[lt]]
        cos_sims = [e.cosine_similarity for e in by_type[lt]]
        ax.plot(
            layer_nums,
            cos_sims,
            marker=".",
            markersize=3,
            linewidth=1,
            label=lt,
            alpha=0.8,
        )
    ax.set_ylabel("Cosine Similarity", fontsize=10)
    ax.set_xlabel("Layer Number", fontsize=10)
    ax.set_title("Direction Preservation", fontsize=12)
    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.4)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=min(len(layer_types), 4))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _plot_kl_and_concentration(errors: list[QuantizationError], pdf, plt) -> None:
    """KL divergence and error concentration plots for all quantization errors."""
    by_target: dict[str, list[QuantizationError]] = defaultdict(list)
    for e in errors:
        by_target[e.target].append(e)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle("Quantization Diagnostics", fontsize=14, fontweight="bold")

    # KL Divergence
    ax = axes[0]
    for target, errs in sorted(by_target.items()):
        by_type: dict[str, list[QuantizationError]] = defaultdict(list)
        for e in errs:
            by_type[_extract_layer_type(e.name)].append(e)
        for lt in sorted(by_type.keys()):
            by_type[lt].sort(key=lambda e: _extract_layer_number(e.name))
            layer_nums = [_extract_layer_number(e.name) for e in by_type[lt]]
            kl_vals = [e.kl_divergence for e in by_type[lt]]
            ax.plot(
                layer_nums,
                kl_vals,
                marker=".",
                markersize=3,
                linewidth=1,
                label=f"{target}/{lt}",
                alpha=0.8,
            )
    ax.set_ylabel("KL Divergence", fontsize=10)
    ax.set_title("Distribution Shift (KL Divergence)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=4)

    # Error Concentration
    ax = axes[1]
    for target, errs in sorted(by_target.items()):
        by_type = defaultdict(list)
        for e in errs:
            by_type[_extract_layer_type(e.name)].append(e)
        for lt in sorted(by_type.keys()):
            by_type[lt].sort(key=lambda e: _extract_layer_number(e.name))
            layer_nums = [_extract_layer_number(e.name) for e in by_type[lt]]
            conc_vals = [e.error_concentration_top1pct for e in by_type[lt]]
            ax.plot(
                layer_nums,
                conc_vals,
                marker=".",
                markersize=3,
                linewidth=1,
                label=f"{target}/{lt}",
                alpha=0.8,
            )
    ax.set_ylabel("Top 1% Error Fraction", fontsize=10)
    ax.set_xlabel("Layer Number", fontsize=10)
    ax.set_title("Error Concentration (higher = outlier-dominated)", fontsize=12)
    ax.axhline(
        y=0.01, color="green", linestyle="--", alpha=0.4, label="uniform baseline"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _plot_comparison_metrics(comparisons: list[LayerComparison], pdf, plt) -> None:
    """Comparison delta chart."""
    by_type: dict[str, list[LayerComparison]] = defaultdict(list)
    for c in comparisons:
        lt = _extract_layer_type(c.name)
        by_type[lt].append(c)

    for lt in by_type:
        by_type[lt].sort(key=lambda c: _extract_layer_number(c.name))

    layer_types = sorted(by_type.keys())

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")

    metric_info = [
        ("l2_distance", "L2 Distance"),
        ("cosine_similarity", "Cosine Similarity"),
        ("relative_change", "Relative Change"),
        ("kl_divergence", "KL Divergence"),
    ]

    for ax, (attr, label) in zip(axes, metric_info):
        for lt in layer_types:
            layer_nums = [_extract_layer_number(c.name) for c in by_type[lt]]
            values = [getattr(c, attr) for c in by_type[lt]]
            ax.plot(
                layer_nums,
                values,
                marker=".",
                markersize=3,
                linewidth=1,
                label=lt,
                alpha=0.8,
            )
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=min(len(layer_types), 4))

    axes[-1].set_xlabel("Layer Number", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
