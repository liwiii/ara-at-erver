# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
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

"""Configuration classes and enums for GenAIQuant quantization pipeline.

This module defines the configuration structure for the GenAIQuant quantization
system, including pipeline modules, algorithms, and evaluation settings.
"""

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from GenAIQuant.observatory.config import ObservatoryConfig

from .algorithm_configs import (
    BitAllocationConfig,
    OutlierReductionConfig,
    PtqConfig,
    QatConfig,
)
from .constants import PipelineModules


class DatasetType(str, Enum):
    """Enumeration of supported dataset types for evaluation.

    WARNING:  This is currently depending on how evaluation and datasets
        are handled. Might be removed later one
    """

    # !Note: This is likely to change with implementation of datasets module

    HUGGINGFACE = "huggingface"
    LOCAL = "local"


class QConfigOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_bits: int = 8
    group_size: int | None = None
    offset_enabled: bool = False
    is_two_power: bool = True
    bit_options: list[int] = [2, 3, 4]
    rounding_mode: Literal["banker", "hardware"] = "banker"

    @field_validator("bit_options", mode="after")
    def validate_bitwidth_options(cls, value: list[int]):
        if not len(value):
            raise ValueError("bitwidth_options can not be an empty list")

        for bitwidth in value:
            if bitwidth < 1 or bitwidth > 32:
                raise ValueError(
                    f"Invalid bitwidth option: {bitwidth} "
                    "Value must be in range: [1, 32]",
                )

        return value


class QConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vision: QConfigOptions
    language: QConfigOptions


class EvaluationConfig(BaseModel):
    """Configuration for model evaluation settings."""

    model_config = ConfigDict(extra="forbid")

    tasks: dict[str, Any]
    dequantized_model_path: Path | None = None
    device_map: str = "auto"
    weight_only: bool = False
    generation: dict[str, Any] | None = None
    no_quantization: bool = False
    log_samples: bool = False
    limit: int = 0
    fallback_generation: dict[str, Any] | None = None
    # Qwen3-style thinking mode for the sanity_check task: when True, the
    # generated thinking block is parsed out and reported separately. Defaults
    # to True to match the chat_template default; safe for non-thinking models
    # since their tokenizers lack the think-end token and parsing is skipped.
    enable_thinking: bool = True
    think_end_token: str = "</think>"
    # Image used by the VLM sanity_check task: a local file path or an
    # HTTP(S) URL. When None, the bundled Qwen-VL demo URL is used. Lets an
    # air-gapped / flaky-network host point the check at a local image
    # instead of relying on the remote URL being reachable.
    sanity_check_image: str | None = None


class QuantizationConfig(BaseModel):
    """Configuration for the quantization pipeline.

    This class combines all quantization-related configurations including
    pipeline modules, outlier reduction, bit allocation, PTQ, and QAT settings.

    Attributes:
        pipeline: List of pipeline modules to execute in order
        outlier_reduction: Configuration for outlier reduction algorithms
        bit_allocation: Configuration for bit allocation algorithms
        ptq: Configuration for Post-Training Quantization
        qat: Configuration for Quantization-Aware Training
    """

    pipeline: list[PipelineModules] = Field(
        default_factory=lambda: [
            PipelineModules.OUTLIER_REDUCTION,
            PipelineModules.BIT_ALLOCATION,
            PipelineModules.QAT,
        ],
        description="The list of modules to be adding to QuantizationPipeline",
    )
    outlier_reduction: OutlierReductionConfig = Field(
        default_factory=OutlierReductionConfig.default,
        description="The configuration for Outlier Reduction Modules",
    )
    bit_allocation: BitAllocationConfig = Field(
        default_factory=BitAllocationConfig.default,
        description="The configuration for Bit Allocation Modules",
    )
    ptq: PtqConfig = Field(
        default_factory=PtqConfig.default,
        description="The configuration for Post-Training Quantization",
    )
    qat: QatConfig = Field(
        default_factory=QatConfig.default,
        description="The configuration for Quantization-Aware Training",
    )

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    @classmethod
    def default(cls):
        """Create a default QuantizationConfig instance.

        Returns:
            QuantizationConfig: A new instance with default settings
        """
        return cls()


def default_activation_qconfig() -> QConfig:
    return QConfig(
        vision=QConfigOptions(
            n_bits=8,
            group_size=64,
            is_two_power=True,
            offset_enabled=False,
            bit_options=[8],
        ),
        language=QConfigOptions(
            n_bits=8,
            group_size=64,
            is_two_power=True,
            offset_enabled=False,
            bit_options=[8],
        ),
    )


def default_weight_qconfig() -> QConfig:
    return QConfig(
        vision=QConfigOptions(
            n_bits=8,
            group_size=None,
            is_two_power=False,
            offset_enabled=False,
            bit_options=[4, 8],
        ),
        language=QConfigOptions(
            n_bits=4,
            group_size=64,
            is_two_power=False,
            offset_enabled=True,
            bit_options=[2, 3, 4],
        ),
    )


def apply_defaults(target_config: dict, section: str, default: BaseModel):
    section_config = target_config.get(section, {})

    for key, value in default.model_dump().items():
        section_config.setdefault(key, value)

    target_config[section] = section_config


def _resolve_group_size(value: int | None) -> int:
    if value is None:
        return -1
    return value


def _normalize_quantization_fields(
    data: dict[str, Any],
) -> None:
    quantization = data.setdefault("quantization", {})

    qat_cfg = quantization.setdefault("qat", {})
    quantization.setdefault("ptq", {})

    mbq_cfg = qat_cfg.get("mbq")
    w_language = data.get("w_qconfig", {}).get("language", {})
    w_vision = data.get("w_qconfig", {}).get("vision", {})

    if "n_bits" in w_language:
        qat_cfg.setdefault("w_bits", w_language["n_bits"])

    if "group_size" in w_language:
        qat_cfg.setdefault("group_size", _resolve_group_size(w_language["group_size"]))

    if isinstance(mbq_cfg, dict):
        if "n_bits" in w_vision:
            mbq_cfg.setdefault("w_bits", w_vision["n_bits"])
        if "group_size" in w_vision and w_vision["group_size"] is not None:
            mbq_cfg.setdefault("group_size", w_vision["group_size"])


class Config(BaseModel):
    """Main configuration class for the GenAIQuant system.

    This is the root configuration class that combines all other configuration
    components including output settings, quantization pipeline, and evaluation.

    Attributes:
        output_dir: Directory path for saving outputs (default: "output")
        quantization: Configuration for the quantization pipeline
        evaluation: Configuration for model evaluation (required)
    """

    output_dir: Path = Field(default=Path("output"))
    device: str = Field(default="cuda:0")

    a_qconfig: QConfig = Field(default_factory=default_activation_qconfig)
    w_qconfig: QConfig = Field(default_factory=default_weight_qconfig)

    fuse_layernorms: bool = Field(
        default=True,
        description="Whether to fuse layer norms into following Conv or Linear layers",
    )
    quantization: QuantizationConfig = Field(
        default_factory=QuantizationConfig.default,
        description="The configuration for setting up the QuantizationPipeline",
    )

    evaluation: EvaluationConfig | None = Field(
        None, description="Configuration for evaluation"
    )

    observatory: ObservatoryConfig | None = Field(
        None, description="Configuration for the Observatory analysis module"
    )

    @classmethod
    def from_dict(cls, data: dict):
        """Create a Config instance from a dictionary.

        Args:
            data: Dictionary containing configuration values

        Returns:
            Config: A new Config instance initialized with the provided data
        """

        w_qconfig = data.setdefault("w_qconfig", {})
        a_qconfig = data.setdefault("a_qconfig", {})

        w_defaults = default_weight_qconfig()
        a_defaults = default_activation_qconfig()

        apply_defaults(w_qconfig, "vision", w_defaults.vision)
        apply_defaults(a_qconfig, "vision", a_defaults.vision)

        apply_defaults(w_qconfig, "language", w_defaults.language)
        apply_defaults(a_qconfig, "language", a_defaults.language)
        _normalize_quantization_fields(data)

        return cls(**data)

    @staticmethod
    def from_file(path: Path | str) -> "Config":
        if isinstance(path, str):
            path = Path(path)

        if not os.path.isfile(path):
            raise FileNotFoundError(f"No Config file found at {path.as_posix()}")

        # Determine file type based on extension
        ext = path.suffix.lower()

        with open(path, "r") as f:
            if ext == ".json":
                data = json.loads(f.read())
            elif ext in [".yaml", ".yml"]:
                data = yaml.safe_load(f)
            else:
                raise ValueError(
                    f"Unsupported file type: {ext}. Use .json, .yaml, or .yml"
                )

        return Config.from_dict(data)
    model_config = ConfigDict(extra="forbid")
