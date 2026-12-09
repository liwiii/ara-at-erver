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

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class ObservatoryStage(str, Enum):
    """Valid observatory pipeline stages."""

    BEFORE_OUTLIER_REDUCTION = "before_outlier_reduction"
    AFTER_OUTLIER_REDUCTION = "after_outlier_reduction"
    BEFORE_BIT_ALLOCATION = "before_bit_allocation"
    AFTER_BIT_ALLOCATION = "after_bit_allocation"
    BEFORE_PTQ = "before_ptq"
    AFTER_PTQ = "after_ptq"
    BEFORE_QAT = "before_qat"
    AFTER_QAT = "after_qat"


VALID_OBSERVATORY_STAGES: frozenset[str] = frozenset(
    {stage.value for stage in ObservatoryStage}
)


class ObservatoryConfig(BaseModel):
    """Configuration for the Observatory analysis module."""

    analyses: list[str] = Field(
        default=["weights"],
        description=(
            "Which analyses to run. Options: "
            "'weights', 'activations', 'quantization', 'comparison'"
        ),
    )

    percentiles: list[float] = Field(
        default=[1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0],
        description="Percentiles to compute for tensor distributions (0-100)",
    )
    histogram_bins: int = Field(
        default=256, ge=16, le=4096, description="Number of histogram bins"
    )

    # Activation analysis
    activation_num_samples: int = Field(
        default=8,
        ge=1,
        description="Number of calibration samples for activation capture",
    )
    activation_dataset: str = Field(
        default="wikitext", description="Dataset for activation calibration"
    )
    activation_seq_length: int = Field(
        default=128, ge=1, description="Sequence length for activation calibration"
    )

    # Comparison
    comparison_model: str | None = Field(
        default=None, description="Second model ID for pairwise comparison"
    )

    # Export
    export_json: bool = Field(default=True)
    export_csv: bool = Field(default=True)
    export_pdf: bool = Field(default=True)

    output_dir: Path | None = Field(
        default=None,
        description="Output directory for observatory results. Defaults to config.output_dir / 'observatory'",
    )

    # Pipeline integration: where to insert observatory snapshots
    stages: list[str] = Field(
        default_factory=list,
        description=(
            "Pipeline stages at which to run observatory snapshots. "
            "Options: 'before_outlier_reduction', 'after_outlier_reduction', "
            "'before_bit_allocation', 'after_bit_allocation', "
            "'before_ptq', 'after_ptq', 'before_qat', 'after_qat'"
        ),
    )

    @field_validator("analyses", mode="after")
    @classmethod
    def validate_analyses(cls, value: list[str]) -> list[str]:
        valid = {"weights", "activations", "quantization", "comparison"}
        for item in value:
            if item not in valid:
                raise ValueError(
                    f"Invalid analysis type: '{item}'. Valid options: {sorted(valid)}"
                )
        return value

    @field_validator("percentiles", mode="after")
    @classmethod
    def validate_percentiles(cls, value: list[float]) -> list[float]:
        for percentile in value:
            if percentile < 0 or percentile > 100:
                raise ValueError(
                    f"Percentile value {percentile} is out of range. "
                    "Percentiles must be between 0 and 100."
                )
        return value

    @field_validator("stages", mode="after")
    @classmethod
    def validate_stages(cls, value: list[str]) -> list[str]:
        # Check for valid stages
        for item in value:
            if item not in VALID_OBSERVATORY_STAGES:
                raise ValueError(
                    f"Invalid observatory stage: '{item}'. "
                    f"Valid options: {sorted(VALID_OBSERVATORY_STAGES)}"
                )

        # Check for duplicate stages to prevent redundant observers
        if len(value) != len(set(value)):
            duplicates = [stage for stage in value if value.count(stage) > 1]
            raise ValueError(
                f"Duplicate observatory stages found: {list(set(duplicates))}. "
                "Each stage can only appear once to prevent redundant observers."
            )

        return value
