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

from __future__ import annotations

from typing import Any, Literal, Type

from pydantic import BaseModel, ConfigDict, Field
from pydantic.functional_validators import field_validator

from ..algorithms.base import Algorithm
from ..algorithms.outlier_reduction.quarot.qutils import RotateMode
from ..config.constants import Modalities, PipelineModules


def _default_algorithm_factory(module):
    from .constants import PipelineModules

    match module:
        case PipelineModules.OUTLIER_REDUCTION:

            def outlier_reduction_factory():
                from ..algorithms.outlier_reduction import QuaRot


                return QuaRot

            return outlier_reduction_factory

        case PipelineModules.QAT:

            def qat_factory():
                from ..algorithms.qat import EfficientQat

                return EfficientQat

            return qat_factory

        case PipelineModules.PTQ:

            def ptq_factory():
                from ..algorithms.ptq import Gptq

                return Gptq

            return ptq_factory

        case PipelineModules.BIT_ALLOCATION:

            def bit_allocation_factory():
                from ..algorithms.bit_allocation import ShortGpt

                return ShortGpt

            return bit_allocation_factory


def _get_algorithm_module(module: PipelineModules):
    match module:
        case PipelineModules.OUTLIER_REDUCTION:
            from ..algorithms import outlier_reduction as algorithms_module
        case PipelineModules.BIT_ALLOCATION:
            from ..algorithms import bit_allocation as algorithms_module
        case PipelineModules.PTQ:
            from ..algorithms import ptq as algorithms_module
        case PipelineModules.QAT:
            from ..algorithms import qat as algorithms_module
        case _:
            raise ValueError(f"Unsupported module: {module}")

    return algorithms_module


def _resolve_algorithm_class(
    value: str | Type[Algorithm], module: PipelineModules
) -> Type[Algorithm]:
    if isinstance(value, type) and issubclass(value, Algorithm):
        value = value.get_name()
    if not isinstance(value, str):
        raise TypeError("algorithm must be a string or Algorithm subclass")

    algorithms_module = _get_algorithm_module(module)
    if value not in algorithms_module.__all__:
        raise ValueError(
            f"Algorithm `{value}` is not available. "
            f"Available algorithms are: {', '.join(algorithms_module.__all__)}"
        )

    algorithm_class = getattr(algorithms_module, value)
    return algorithm_class


class BaseAlgorithmConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    extra_modalities: list[Modalities] = Field(
        default_factory=list,
        description="Extra modalities to optionally include for optimization",
    )

    def is_vision_enabled(self):
        return Modalities.VISION in self.extra_modalities


class OutlierReductionConfig(BaseAlgorithmConfig):
    """Configuration for outlier reduction algorithms.

    Vision Modality is ENABLED by default

    Attributes:
        algorithm: The outlier reduction algorithm to use (default: QuaRot)
    """

    algorithm: Type[Algorithm] | str = Field(
        default_factory=_default_algorithm_factory(PipelineModules.OUTLIER_REDUCTION),  # type: ignore[arg-type]
        description="The outlier reduction algorithm to use",
    )
    online: bool = Field(
        default=False,
        description="Whether or not to use online hooks (operations on activations)",
    )
    rotate_mode: RotateMode = Field(
        default=RotateMode.HADAMARD, 
        description="What type of rotation matrix to use",
    )
    extra_modalities: list[Modalities] = Field(
        default_factory=lambda: [Modalities.VISION],
        description="Extra modalities to use",
    )
    ln_to_rms: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Config blob for the LayerNorm->RMSNorm conversion. Consumed by "
            "the standalone LnToRmsConversion algorithm and by QuaRot when "
            "`pre_convert_ln_to_rms.enabled` is true. Keys: target_submodule, "
            "eps, recenter_out_proj, recenter_embeddings, target_patterns, "
            "extra_linears_for_final_norm, embedding_attr_candidates, "
            "skip_final_norm, verbose."
        ),
    )
    pre_convert_ln_to_rms: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "If non-empty and `enabled` is true, run the LN->RMS conversion "
            "inline at the start of QuaRot (needed to rotate a LayerNorm-based "
            "vision tower, e.g. Qwen3-VL). Same body as `ln_to_rms` plus an "
            "`enabled: true|false` switch."
        ),
    )

    @field_validator("algorithm", mode="before")
    @classmethod
    def validate_algorithm(cls, value: str | Type[Algorithm]) -> Type[Algorithm]:
        return _resolve_algorithm_class(value, PipelineModules.OUTLIER_REDUCTION)

    @classmethod
    def default(cls) -> "OutlierReductionConfig":
        """Create a default OutlierReductionConfig instance.

        Returns:
            OutlierReductionConfig: A new instance with default settings
        """
        return cls()


class BitAllocationConfig(BaseAlgorithmConfig):
    """Configuration for bit allocation algorithms in quantization.

    Attributes:
        algorithm (Type[BitAllocation] | str):
            Bit allocation algorithm. Defaults to standard method.

        dataset_name (str):
            Dataset for calibration. Defaults to "wikitext".

        num_samples (int):
            Number of calibration samples. Defaults to 128.

        seq_len (int):
            Sequence length for samples. Defaults to 2048.

        seed (int):
            Seed for calibration sampling. Defaults to 0.

        cache_calib (bool):
            Cache calibration data on disk to reuse across runs. Defaults to True.

        prune_percentage (float):
            Used to determine the number of layers to prune for all modalities.
            Value should be between 0 and 1

        use_jacobian (bool):
            Use Jacobian-based method. Defaults to False.
    Raises:
        ValueError: If invalid algorithm or bitwidth is specified.
    """

    algorithm: Type[Algorithm] | str = Field(
        default_factory=_default_algorithm_factory(PipelineModules.BIT_ALLOCATION),  # type: ignore[arg-type]
    )

    dataset_name: str = Field(default="wikitext")
    num_samples: int = Field(default=128, ge=1)
    seq_len: int = Field(default=1024, ge=1)
    use_jacobian: bool = False
    prune_percentage: float = Field(default=0.25, ge=0, le=1)
    seed: int = Field(default=0, ge=0)
    cache_calibration_data: bool = Field(default=False)

    @field_validator("algorithm", mode="before")
    @classmethod
    def validate_algorithm(cls, value: str | Type[Algorithm]) -> Type[Algorithm]:
        return _resolve_algorithm_class(value, PipelineModules.BIT_ALLOCATION)

    @classmethod
    def default(cls) -> "BitAllocationConfig":
        """Create a default BitAllocationConfig instance.

        Returns:
            BitAllocationConfig: A new instance with default settings
        """
        return cls()


class PtqConfig(BaseAlgorithmConfig):
    """Configuration for Post-Training Quantization (PTQ) algorithms.

    Attributes:
        algorithm: The PTQ algorithm to use (default: Gptq)
    """

    algorithm: Type[Algorithm] | str = Field(
        default_factory=_default_algorithm_factory(PipelineModules.PTQ),  # type: ignore[arg-type]
        description="The PTQ algorithm to use",
    )
    num_samples: int = Field(default=128)
    dataset_name: str = Field(
        default="wikitext",
        description="Dataset to use for calibration",
    )

    @field_validator("algorithm", mode="before")
    @classmethod
    def validate_algorithm(cls, value: str | Type[Algorithm]) -> Type[Algorithm]:
        return _resolve_algorithm_class(value, PipelineModules.PTQ)

    @classmethod
    def default(cls) -> "PtqConfig":
        """Create a default PtqConfig instance.

        Returns:
            PtqConfig: A new instance with default settings
        """
        return cls()


class MbqConfig(BaseModel):
    """Configuration for Multimodal Block-wise QAT (MBQ) for vision towers.

    When enabled, this controls vision-tower quantization settings such as
    dataset, training hyperparameters, KD loss, and bitwidth overrides.
    """

    enabled: bool = Field(default=False, description="Enable MBQ for vision tower")
    dataset_name: str = Field(
        default="lmms-lab/COCO-Caption2017",
        description="Multimodal calibration dataset",
    )
    batch_size: int = Field(default=2, ge=1)
    epochs: int = Field(default=2, ge=0)
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    w_bits: int = Field(default=4, ge=1)
    group_size: int = Field(default=128, ge=0)
    real_quant: bool = Field(default=False)
    teacher_device: str | None = Field(
        default=None,
        description="Device for the teacher model copy (e.g., 'cpu', 'cuda:1')."
        " Defaults to the main QAT device.",
    )
    early_stop: int = Field(default=0, ge=0)
    off_load_to_disk: bool = Field(default=False)
    mode: Literal["block", "kd_block", "global_kd"] = Field(
        default="block",
        description=(
            "Training mode: 'block' for feature reconstruction, "
            "'kd_block' for per-block KD using teacher logits, "
            "'global_kd' reserved for future end-to-end KD."
        ),
    )

    # KD/reconstruction options (default aligns with existing block_ap which uses MSE)
    kd_enabled: bool = Field(default=True)
    tau: float = Field(default=0.7)
    kd_weight: float = Field(default=1.0)
    vision_weight: float = Field(
        default=0.1, description="Relative weight for the vision-token KD loss"
    )
    language_weight: float = Field(
        default=1.0, description="Relative weight for the language-token KD loss"
    )
    reweight: bool = Field(
        default=True,
        description=(
            "Reweight modality losses based on token counts to balance gradients"
        ),
    )
    train_size: int | None = Field(
        default=None,
        description="Optional override for number of MBQ training samples"
        "; defaults to QAT train_size when unset",
    )
    val_size: int | None = Field(
        default=None,
        description="Optional override for number of MBQ validation samples; "
        "defaults to QAT val_size when unset",
    )
    vision_token_ids: list[int] = Field(
        default_factory=list,
        description="Token ids that correspond to image tokens for modality masking",
    )

    # Optional per-layer bitwidth overrides for the vision tower
    vision_bitwidth_overrides: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def default(cls) -> "MbqConfig":
        return cls()


class QatConfig(BaseAlgorithmConfig):
    """Configuration for Quantization-Aware Training (QAT) algorithms.

    Attributes:
        algorithm: The QAT algorithm to use (default: EfficientQat)
    """

    algorithm: Type[Algorithm] | str = Field(
        default_factory=_default_algorithm_factory(PipelineModules.QAT),  # type: ignore[arg-type]
        description="The QAT algorithm to use",
    )

    cache_dir: str = Field(default="./cache/EfficientQAT/")
    save_quant_dir: bool = Field(default=True)
    real_quant: bool = Field(default=False)
    dataset_name: str = Field(default="wikitext")
    training_seqlen: int = Field(default=2048)
    train_size: int = Field(default=4096)
    val_size: int = Field(default=64)
    train_size_in_memory: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum number of calibration samples to keep in RAM at once during block"
            "QAT. "
            "Defaults to train_size (i.e., keep everything in memory)."
        ),
    )
    multimodal: bool = Field(default=False)
    batch_size: int = Field(default=2)
    seed: int = Field(default=0)
    epochs: int = Field(default=2)
    w_bits: int = Field(default=4)
    group_size: int = Field(default=128)
    quant_lr: float = Field(default=1e-4)
    weight_lr: float = Field(default=1e-5)
    min_lr_factor: int = Field(default=20)
    clip_grad: float = Field(default=0.5)
    wd: int = Field(default=0)
    early_stop: int = Field(default=0)
    off_load_to_disk: bool = Field(default=False)
    e2e: dict = Field(default_factory=dict)

    vlm_distillation: dict = Field(default_factory=dict)
    vision_block_ap: dict = Field(default_factory=dict)
    target_dtype: str | None = Field(
        default=None,
        description="Optional override for the target dtype (e.g., float16, bfloat16)",
    )

    @field_validator("algorithm", mode="before")
    @classmethod
    def validate_algorithm(cls, value: str | Type[Algorithm]) -> Type[Algorithm]:
        return _resolve_algorithm_class(value, PipelineModules.QAT)

    @classmethod
    def default(cls) -> "QatConfig":
        """Create a default QatConfig instance.

        Returns:
            QatConfig: A new instance with default settings
        """
        return cls()

    # MBQ configuration for optional vision-tower quantization
    mbq: MbqConfig | None = Field(default=None)

    @field_validator("mbq", mode="before")
    @classmethod
    def _coerce_mbq(cls, value):
        if value in (None, {}, []):
            return None
        return value
