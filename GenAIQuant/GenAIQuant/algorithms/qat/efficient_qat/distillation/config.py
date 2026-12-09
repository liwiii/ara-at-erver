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
class DistillConfig:
    """User-tunable knobs for the EAKLD + AFD distillation stage.

    Attributes:
        enabled: Master switch. When False (default), main_e2e.py runs
            the original Seq2SeqTrainer path with no teacher load.
        teacher_model_id: HuggingFace repo id or local path of the FP
            teacher. If None, we fall back to the student's ``model_id``
            (typical for QAT: BF16 source -> quantised student).
        teacher_dtype: ``"bfloat16"`` / ``"float16"`` / ``"float32"``.
            None lets the teacher follow the trainer target dtype.
        teacher_device: ``"cuda"``, ``"cuda:1"``, ``"cpu"``, or None to
            share the student's device. Use a separate device when the
            two models do not fit together on one GPU.
        alpha_task: Weight on the standard causal-LM cross-entropy.
        alpha_logit: Weight on the EAKLD logit-distillation term.
        alpha_feature: Weight on the AFD feature-distillation term.
        eakld_k: Reference vocab size for the entropy normaliser
            (paper default: 16).
        eakld_temperature: Softmax temperature for EAKLD. Paper uses 1.0.
        afd_k: Number of teacher layers selected for feature MSE
            (paper default: 3).
        afd_reselect_every: Recompute the layer selection every N
            training steps. ``1`` (default) matches the paper. Larger
            values trade adaptivity for compute, useful for very long
            runs where the teacher's similarity profile is stable.
        log_components: If True, the trainer logs forward-KL, reverse-KL,
            lambda, and the selected AFD layer ids on each logging step.
    """

    enabled: bool = False
    teacher_model_id: Optional[str] = None
    teacher_dtype: Optional[str] = None
    teacher_device: Optional[str] = None

    alpha_task: float = 1.0
    alpha_logit: float = 1.0
    alpha_feature: float = 1.0

    eakld_k: int = 16
    eakld_temperature: float = 1.0

    afd_k: int = 3
    afd_reselect_every: int = 1

    log_components: bool = True

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "DistillConfig":
        """Build a DistillConfig from a plain dict (the yaml shape).

        Unknown keys raise -> typos in a yaml shouldn't silently disable a
        knob. Use this directly from ``main_e2e.py`` after pulling the
        ``distill`` subdict out of ``qat.e2e``.
        """
        if raw is None:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(raw.keys()) - known
        if unknown:
            raise ValueError(
                f"Unknown distillation config keys: {sorted(unknown)}. "
                f"Valid keys are: {sorted(known)}"
            )
        return cls(**raw)

    def validate(self) -> None:
        """Sanity-check coefficient ranges; called once at trainer init."""
        if self.alpha_task < 0 or self.alpha_logit < 0 or self.alpha_feature < 0:
            raise ValueError(
                "DistillConfig: alpha_* must be non-negative; got "
                f"task={self.alpha_task} logit={self.alpha_logit} "
                f"feature={self.alpha_feature}"
            )
        if self.eakld_k < 2:
            raise ValueError(f"DistillConfig: eakld_k must be >= 2, got {self.eakld_k}")
        if self.afd_k < 1:
            raise ValueError(f"DistillConfig: afd_k must be >= 1, got {self.afd_k}")
        if self.afd_reselect_every < 1:
            raise ValueError(
                "DistillConfig: afd_reselect_every must be >= 1, got "
                f"{self.afd_reselect_every}"
            )
        if self.eakld_temperature <= 0:
            raise ValueError(
                "DistillConfig: eakld_temperature must be > 0, got "
                f"{self.eakld_temperature}"
            )
