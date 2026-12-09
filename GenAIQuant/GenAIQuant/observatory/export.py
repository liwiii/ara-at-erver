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

import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from GenAIQuant.logger import logger

if TYPE_CHECKING:
    from .metrics import ObservatoryReport


def _serialize_report(report: ObservatoryReport) -> dict:
    """Convert an ObservatoryReport to a JSON-serializable dict.

    Histograms are included in the JSON export for completeness.
    """
    return asdict(report)


def export_json(report: ObservatoryReport, path: Path) -> None:
    os.makedirs(path.parent, exist_ok=True)
    data = _serialize_report(report)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Observatory: JSON report saved to %s", path)


def export_csv(report: ObservatoryReport, output_dir: Path) -> None:
    """Export scalar metrics as CSV files (one per analysis type)."""
    os.makedirs(output_dir, exist_ok=True)

    if report.weight_stats:
        _write_tensor_stats_csv(report.weight_stats, output_dir / "weight_stats.csv")

    if report.activation_stats:
        _write_tensor_stats_csv(
            report.activation_stats, output_dir / "activation_stats.csv"
        )

    if report.input_activation_stats:
        _write_tensor_stats_csv(
            report.input_activation_stats, output_dir / "input_activation_stats.csv"
        )

    if report.quantization_errors:
        _write_quant_csv(
            report.quantization_errors, output_dir / "quantization_errors.csv"
        )

    if report.comparisons:
        _write_comparison_csv(report.comparisons, output_dir / "comparisons.csv")


def _write_tensor_stats_csv(stats: list, path: Path) -> None:
    fieldnames = [
        "name",
        "shape",
        "dtype",
        "num_elements",
        "mean",
        "std",
        "min",
        "max",
        "abs_mean",
        "l1_norm",
        "l2_norm",
        "sparsity",
    ]

    # Add percentile columns dynamically from the first entry
    pct_keys: list[str] = []
    if stats and stats[0].percentiles:
        pct_keys = sorted(stats[0].percentiles.keys())
        fieldnames.extend(pct_keys)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in stats:
            row = {
                "name": s.name,
                "shape": str(s.shape),
                "dtype": s.dtype,
                "num_elements": s.num_elements,
                "mean": s.mean,
                "std": s.std,
                "min": s.min,
                "max": s.max,
                "abs_mean": s.abs_mean,
                "l1_norm": s.l1_norm,
                "l2_norm": s.l2_norm,
                "sparsity": s.sparsity,
            }
            for k in pct_keys:
                row[k] = s.percentiles.get(k, "")
            writer.writerow(row)

    logger.info("Observatory: CSV saved to %s", path)


def _write_quant_csv(errors: list, path: Path) -> None:
    fieldnames = [
        "name",
        "n_bits",
        "group_size",
        "target",
        "mse",
        "rmse",
        "mae",
        "snr_db",
        "cosine_similarity",
        "max_abs_error",
        "sparsity_original",
        "sparsity_quantized",
        "kl_divergence",
        "error_concentration_top1pct",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in errors:
            writer.writerow(asdict(e))

    logger.info("Observatory: CSV saved to %s", path)


def _write_comparison_csv(comparisons: list, path: Path) -> None:
    fieldnames = [
        "name",
        "l2_distance",
        "cosine_similarity",
        "relative_change",
        "kl_divergence",
        "mae",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in comparisons:
            writer.writerow(asdict(c))

    logger.info("Observatory: CSV saved to %s", path)
