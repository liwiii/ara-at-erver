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

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import is_main_process

from ..base import Qat
from .config import VlmDistillationConfig
from .stage1_adaround import run_stage1_adaround

if TYPE_CHECKING:
    from GenAIQuant.config import Config
    from GenAIQuant.interfaces import ModuleInterface


def _read_vlm_distill_dict(qat_cfg) -> dict:
    """Pull the algorithm-specific config blob out of QatConfig.

    The blob lives either in a dedicated ``vlm_distillation`` field (preferred)
    or under ``e2e.vlm_distillation`` for users who don't want to touch the
    global schema.
    """
    direct = getattr(qat_cfg, "vlm_distillation", None)
    if isinstance(direct, dict) and direct:
        return direct
    e2e = getattr(qat_cfg, "e2e", None)
    if isinstance(e2e, dict) and isinstance(e2e.get("vlm_distillation"), dict):
        return e2e["vlm_distillation"]
    return {}


def _parse_teacher_dtype(
    explicit: Optional[str], default_dtype: torch.dtype
) -> torch.dtype:
    """Parse the teacher dtype string from config; default to the student's dtype."""
    if not explicit:
        return default_dtype
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(explicit.lower(), default_dtype)


def _resolve_teacher_device(
    explicit: Optional[str], student_device: torch.device
) -> torch.device:
    """Pick a teacher placement: explicit config wins, else co-locate with student.

    Supports ``cpu``, ``cuda``, ``cuda:N``, and ``mps``. When the requested
    device is unavailable we fall back to the student's device with a warning
    so a stale config file does not silently OOM the host.
    """
    if not explicit:
        return student_device
    requested = torch.device(explicit)
    if requested.type == "cuda" and not torch.cuda.is_available():
        logger.warning(
            "vlm_distillation: teacher_device=%s requested but CUDA is unavailable; "
            "falling back to %s",
            explicit,
            student_device,
        )
        return student_device
    if (
        requested.type == "cuda"
        and requested.index is not None
        and requested.index >= torch.cuda.device_count()
    ):
        logger.warning(
            "vlm_distillation: teacher_device=%s out of range (%d GPUs available); "
            "falling back to %s",
            explicit,
            torch.cuda.device_count(),
            student_device,
        )
        return student_device
    return requested


def _load_teacher_vlm(model_id: str, dtype: torch.dtype, device: torch.device):
    """Load a frozen full-precision teacher VLM on ``device``.

    We use ``AutoModelForImageTextToText`` first (covers Qwen2/3-VL, LLaVA,
    Idefics, etc.) and fall back to ``AutoModelForCausalLM`` for text-only
    cases. Imported lazily so the module imports cleanly even on transformers
    builds where one of the Auto classes is absent.
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    logger.info(
        "vlm_distillation: loading FP teacher %s on %s (%s)", model_id, device, dtype
    )
    try:
        teacher = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        )
    except Exception as exc:  # pragma: no cover - HF fallback path
        logger.warning(
            "vlm_distillation: AutoModelForImageTextToText failed (%s); "
            "falling back to AutoModelForCausalLM",
            exc,
        )
        teacher = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        )
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    teacher.to(device)
    return teacher


def _build_teacher_visual_calls(
    teacher_model: torch.nn.Module,
    processor,
    dataset_name: str,
    num_samples: int,
    device: torch.device,
) -> list[tuple[tuple, dict]]:
    from GenAIQuant.utils.dataset_utils_vl import get_vl_dataset

    train_samples, _ = get_vl_dataset(
        processor=processor,
        dataset_name=dataset_name,
        train_size=num_samples,
        val_size=0,
        seed=42,
    )

    calls: list[tuple[tuple, dict]] = []
    for batch, _ in train_samples:
        pixel_values = batch.get("pixel_values")
        if pixel_values is None:
            continue
        kwargs: dict = {}
        for k in ("image_grid_thw", "video_grid_thw"):
            if k in batch and isinstance(batch[k], torch.Tensor):
                kwargs["grid_thw"] = batch[k].to(device)
                break
        calls.append(((pixel_values.to(device),), kwargs))
    return calls


class VlmDistillation(Qat):

    def __init__(self, config: "Config") -> None:
        super().__init__(config)
        self._config = config

    def _resolve_device(self) -> torch.device:
        return torch.device(self._config.device)

    def _resolve_dtype(self, fallback: torch.dtype = torch.bfloat16) -> torch.dtype:
        device = self._resolve_device()
        if device.type == "cpu":
            return torch.float32
        return fallback

    def _build_config(self) -> VlmDistillationConfig:
        qat_cfg = self._config.quantization.qat
        raw = _read_vlm_distill_dict(qat_cfg)
        cfg = VlmDistillationConfig.from_mapping(raw)
        cfg.validate()
        return cfg

    def forward(self, interface: "ModuleInterface", **kwargs) -> "ModuleInterface":
        cfg = self._build_config()
        device = self._resolve_device()
        dtype = self._resolve_dtype()

        model = interface.model
        if not model.is_multimodal:
            raise RuntimeError(
                "VlmDistillation requires a multimodal model; got LLM-only "
                f"model_id={model.model_id}"
            )

        processor = interface.processor
        if processor is None:
            raise RuntimeError(
                "VlmDistillation requires a HF processor; none found on the interface"
            )

        student = model.model
        student.to(device)

        teacher_device = _resolve_teacher_device(
            cfg.stage3.teacher_device, student_device=device
        )
        teacher_dtype = _parse_teacher_dtype(cfg.stage3.teacher_dtype, dtype)

        if cfg.use_pipeline_state_as_teacher:
            logger.info(
                "vlm_distillation: snapshotting in-memory model as teacher "
                "(deepcopy of post-pipeline state)"
            )
            teacher = deepcopy(student)
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.eval()
            teacher.to(teacher_device, dtype=teacher_dtype)
        else:
            teacher_model_id = cfg.teacher_model_id or model.model_id
            teacher = _load_teacher_vlm(teacher_model_id, teacher_dtype, teacher_device)
        if teacher_device != device:
            logger.info(
                "vlm_distillation: teacher on %s, student on %s (cross-device distill)",
                teacher_device,
                device,
            )

        output_root = Path(self._config.output_dir) / cfg.output_subdir
        output_root.mkdir(parents=True, exist_ok=True)

        if cfg.stage1.enabled:
            student_visual = (
                student.visual if hasattr(student, "visual") else student.model.visual
            )
            teacher_visual = (
                teacher.visual if hasattr(teacher, "visual") else teacher.model.visual
            )

            teacher_calls = _build_teacher_visual_calls(
                teacher_model=teacher,
                processor=processor,
                dataset_name=cfg.stage1.dataset_name,
                num_samples=cfg.stage1.calibration_size,
                device=device,
            )
            if not teacher_calls:
                logger.warning(
                    "vlm_distillation.stage1: no calibration images extracted; "
                    "Stage 1 will be skipped"
                )
            else:
                run_stage1_adaround(
                    visual_tower=student_visual,
                    teacher_visual_tower=teacher_visual,
                    blocks_attr="blocks",
                    teacher_calls=teacher_calls,
                    config=cfg.stage1,
                    device=device,
                )
                if cfg.save_intermediate and is_main_process():
                    student.save_pretrained(output_root / "after_stage1")


        if cfg.stage2.enabled:
            from .stage2_projector import run_stage2_projector_alignment

            run_stage2_projector_alignment(
                student_model=student,
                teacher_model=teacher,
                processor=processor,
                config=cfg.stage2,
                device=device,
                output_dir=str(output_root / "stage2"),
            )
            if cfg.save_intermediate and is_main_process():
                student.save_pretrained(output_root / "after_stage2")

        if cfg.stage3.enabled:
            from .stage3_distill_qat import run_stage3_distill_qat

            run_stage3_distill_qat(
                student_model=student,
                teacher_model=teacher,
                processor=processor,
                config=cfg.stage3,
                device=device,
                output_dir=str(output_root / "stage3"),
            )

        # Release the teacher so downstream eval gets the memory back.
        del teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        interface.model.model = student
        return interface
