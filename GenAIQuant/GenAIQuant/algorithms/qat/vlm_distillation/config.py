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
from typing import Any, Mapping, Optional


@dataclass
class QuantSettings:
    """Per-component quantization settings (bilevel group quantization)."""

    w_bits: int = 4
    group_size: int = 128
    second_level_group_size: int = 32
    a_bits: int = 16
    a_group_size: int = -1
    a_symmetric: bool = True
    a_dynamic: bool = True
    a_rounding_mode: str = "banker"  # "banker" | "hardware" (Ara2 round-half-up)

    def validate(self) -> None:
        if self.w_bits < 2 or self.w_bits > 16:
            raise ValueError(f"w_bits must be in [2,16], got {self.w_bits}")
        if self.a_bits < 2 or self.a_bits > 16:
            raise ValueError(f"a_bits must be in [2,16], got {self.a_bits}")
        if self.group_size <= 0 and self.group_size != -1:
            raise ValueError(f"group_size must be -1 or positive, got {self.group_size}")


@dataclass
class AsymmetricClippingConfig:
    """Offline asymmetric clipping that initialises the quantizer before QAT.

    For each ``nn.Linear`` we sweep clipping bounds ``(alpha, beta)`` and pick
    the pair that minimises ``||W_q x - W x||`` on a small calibration set.
    Cheap to run and meaningfully stabilises low-bit training.
    """

    enabled: bool = True
    num_samples: int = 32
    grid_alpha: int = 5
    grid_beta: int = 5
    search_range: float = 0.2  # explore [1 - r, 1] negative side, [1, 1 + r] positive
    batch_size: int = 1


@dataclass
class Stage1AdaRoundConfig:
    """AdaRound on the visual tower (ViT blocks).

    Block-wise reconstruction: each ViT block's quantised output is matched to
    the floating-point teacher's output via MSE, with the per-weight rounding
    decisions modelled as soft Bernoulli variables (Nagel 2020).
    """

    enabled: bool = True
    dataset_name: str = "HuggingFaceH4/llava-instruct-mix-vsft"
    calibration_size: int = 128
    iterations_per_block: int = 1000
    warmup_iterations: int = 200
    learning_rate: float = 1e-3
    rounding_weight: float = 0.01
    rounding_beta_start: float = 20.0
    rounding_beta_end: float = 2.0
    batch_size: int = 1
    seed: int = 42
    weight_mode: str = "adaround"
    quant_lr: float = 1e-4   # scale_weight mode: lr for quantizer scale/zero
    weight_lr: float = 0.0   # scale_weight mode: lr for weights (0 = frozen)
    quant: QuantSettings = field(
        default_factory=lambda: QuantSettings(w_bits=2, group_size=16)
    )
    asymmetric_clipping: AsymmetricClippingConfig = field(
        default_factory=AsymmetricClippingConfig
    )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "Stage1AdaRoundConfig":
        if raw is None:
            return cls()
        raw = dict(raw)
        if "quant" in raw and isinstance(raw["quant"], Mapping):
            raw["quant"] = QuantSettings(**raw["quant"])
        if "asymmetric_clipping" in raw and isinstance(raw["asymmetric_clipping"], Mapping):
            raw["asymmetric_clipping"] = AsymmetricClippingConfig(**raw["asymmetric_clipping"])
        return cls(**raw)


@dataclass
class Stage2ProjectorConfig:
    """Projector (visual merger) alignment training.

    The quantised ViT (qViT) is frozen. The projector is trained so that the
    qViT -> projector path reproduces the teacher's (BF16 ViT -> projector)
    output. Loss = MSE on merger output, optionally + MSE on first LLM token
    embedding produced from the merged features.
    """

    enabled: bool = True
    dataset_name: str = "HuggingFaceH4/llava-instruct-mix-vsft"
    train_size: int = 8192
    val_size: int = 64
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    feature_loss_weight: float = 1.0
    align_llm_input_weight: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42
    # Projector itself is FP16/BF16 (not quantised) by default - matches paper.
    quantize_projector: bool = False
    projector_quant: QuantSettings = field(
        default_factory=lambda: QuantSettings(w_bits=8, group_size=128)
    )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "Stage2ProjectorConfig":
        if raw is None:
            return cls()
        raw = dict(raw)
        if "projector_quant" in raw and isinstance(raw["projector_quant"], Mapping):
            raw["projector_quant"] = QuantSettings(**raw["projector_quant"])
        return cls(**raw)


@dataclass
class Stage3DistillConfig:
    """Distillation-enhanced QAT on the language module.

    Loss = lambda * KL(P_T || P_S) + (1 - lambda) * KL(P_S || P_T) + zeta * CE
    where lambda is updated each step from the running teacher token confidence.
    """

    enabled: bool = True
    dataset_name: str = "HuggingFaceH4/llava-instruct-mix-vsft"
    train_size: int = 16384
    val_size: int = 128
    epochs: int = 1
    batch_size: int = 1
    quantize_lm_head: bool = True
    gradient_accumulation_steps: int = 8
    weight_lr: float = 1e-5
    quant_lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    warmup_ratio: float = 0.03
    seed: int = 42

    # Loss weighting (paper: lambda = zeta = 1)
    distill_weight: float = 1.0
    task_weight: float = 1.0

    # Distillation method. One of:
    #   adaptive_kl  -> SPEED-Q (gamma * fkl + (1-gamma) * rkl)
    #   forward_kl   -> KL(P_T || P_S) only
    #   reverse_kl   -> KL(P_S || P_T) only
    #   symmetric_kl -> 0.5 * (fkl + rkl)
    #   hinton       -> classic high-T forward KL (Hinton 2015)
    #   mse_logits   -> raw L2 between logits
    #   jsd          -> Jensen-Shannon divergence
    method: str = "adaptive_kl"

    # Adaptive forward/reverse KL combination (used by method='adaptive_kl')
    use_adaptive_gamma: bool = True
    gamma_init: float = 0.5
    gamma_warmup_steps: int = 100
    fixed_gamma: float = 0.5  # used when use_adaptive_gamma=False
    temperature: float = 1.0

    # Distillation flavour
    distill_target: str = "logits"  # "logits" or "logits+features"
    afd_k: int = 0  # 0 disables AFD feature distillation
    afd_weight: float = 1.0
    afd_reselect_every: int = 1

    # Teacher
    teacher_dtype: Optional[str] = None  # None -> bfloat16
    teacher_device: Optional[str] = None  # None -> same as student

    quant: QuantSettings = field(
        default_factory=lambda: QuantSettings(w_bits=2, group_size=16)
    )

    # Asymmetric clipping init for the LLM linears
    asymmetric_clipping: AsymmetricClippingConfig = field(
        default_factory=AsymmetricClippingConfig
    )

    log_every: int = 20

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "Stage3DistillConfig":
        if raw is None:
            return cls()
        raw = dict(raw)
        if "quant" in raw and isinstance(raw["quant"], Mapping):
            raw["quant"] = QuantSettings(**raw["quant"])
        if "asymmetric_clipping" in raw and isinstance(raw["asymmetric_clipping"], Mapping):
            raw["asymmetric_clipping"] = AsymmetricClippingConfig(**raw["asymmetric_clipping"])
        return cls(**raw)


@dataclass
class VlmDistillationConfig:
    """Top-level config consumed by the ``VlmDistillation`` algorithm.

    Layout expected in YAML::

        qat:
            algorithm: VlmDistillation
            multimodal: true
            vlm_distillation:
                teacher_model_id: null   # falls back to student model_id
                output_subdir: vlm_distillation
                stage1: {...}
                stage2: {...}
                stage3: {...}
    """

    teacher_model_id: Optional[str] = None
    output_subdir: str = "vlm_distillation"
    save_intermediate: bool = True
    log_components: bool = True
    use_pipeline_state_as_teacher: bool = False

    stage1: Stage1AdaRoundConfig = field(default_factory=Stage1AdaRoundConfig)
    stage2: Stage2ProjectorConfig = field(default_factory=Stage2ProjectorConfig)
    stage3: Stage3DistillConfig = field(default_factory=Stage3DistillConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "VlmDistillationConfig":
        if raw is None:
            return cls()
        raw = dict(raw)
        if "stage1" in raw:
            raw["stage1"] = Stage1AdaRoundConfig.from_mapping(raw["stage1"])
        if "stage2" in raw:
            raw["stage2"] = Stage2ProjectorConfig.from_mapping(raw["stage2"])
        if "stage3" in raw:
            raw["stage3"] = Stage3DistillConfig.from_mapping(raw["stage3"])

        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(raw.keys()) - known
        if unknown:
            raise ValueError(
                f"Unknown vlm_distillation keys: {sorted(unknown)}. "
                f"Valid keys: {sorted(known)}"
            )
        return cls(**raw)

    def validate(self) -> None:
        self.stage1.quant.validate()
        self.stage2.projector_quant.validate()
        self.stage3.quant.validate()
        if not (self.stage1.enabled or self.stage2.enabled or self.stage3.enabled):
            raise ValueError("VlmDistillation: at least one stage must be enabled.")

        # Only validate the distillation method when Stage 3 will actually run,
        # so a stage1-only configuration does not require the (Stage-3) losses
        # module to be present.
        if self.stage3.enabled:
            from .losses import DISTILL_METHODS

            if self.stage3.method not in DISTILL_METHODS:
                raise ValueError(
                    f"Stage3DistillConfig.method='{self.stage3.method}' is not "
                    f"recognised. Choose one of: {', '.join(DISTILL_METHODS)}"
                )
