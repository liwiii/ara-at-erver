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

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import barrier, is_main_process
from GenAIQuant.utils.dtype import parse_dtype, preferred_dtype_for_device

from ..base import Qat
from .block_ap import CHECKPOINT_ENABLED as BLOCK_AP_CHECKPOINT_ENABLED
from .block_ap import CHECKPOINT_STAGE as BLOCK_AP_CHECKPOINT_STAGE
from .block_ap import _checkpoint_root as _block_ap_checkpoint_root
from .checkpointing import CheckpointManager, is_stage_completed
from .main_block_ap import main_block
from .main_e2e import (
    E2E_CHECKPOINT_ENABLED,
    E2E_CHECKPOINT_STAGE,
    _e2e_checkpoint_root,
    e2e_qp,
)
from .mbq import (
    MBQ_CHECKPOINT_ENABLED,
    MBQ_CHECKPOINT_STAGE,
    _mbq_checkpoint_root,
    main_vision,
)

if TYPE_CHECKING:
    from GenAIQuant.config import Config
    from GenAIQuant.interfaces import ModuleInterface


class EfficientQat(Qat):
    def __init__(self, config: Config):
        super().__init__(config)
        self._config = config

    def _resolve_target_dtype(self, model) -> torch.dtype:
        qat_cfg = self._config.quantization.qat
        device = torch.device(self._config.device)

        override = parse_dtype(qat_cfg.target_dtype)
        if override is not None:
            return torch.float32 if device.type == "cpu" else override

        if device.type == "cpu":
            return torch.float32

        inferred = model.language_dtype
        if isinstance(inferred, torch.dtype):
            return inferred

        return preferred_dtype_for_device(device)

    def forward(self, interface: ModuleInterface, **kwargs):
        model = interface.model
        qat_cfg = self._config.quantization.qat
        resolved_dtype = self._resolve_target_dtype(model)
        logger.info("QAT: using target dtype %s", resolved_dtype)

        processor = None
        tokenizer = None
        if model.is_multimodal:
            processor = interface.processor
            if processor and hasattr(processor, "tokenizer"):
                tokenizer = processor.tokenizer

        if tokenizer is None:
            tokenizer = interface.tokenizer

            if model.is_multimodal and processor is None:
                logger.warning(
                    "Multimodal model_id=%s is using tokenizer only; vision"
                    " QAT may be skipped.",
                    model.model_id,
                )
        original_target_dtype = qat_cfg.target_dtype
        try:
            # Stage implementations expect torch.dtype here even though config parsing starts from str.
            qat_cfg.target_dtype = resolved_dtype

            updated_model = main_block(
                interface=interface,
                tokenizer=tokenizer,
                processor=processor,
                config=self._config,
            )

            updated_model = interface.model

            vba_dict = (
                qat_cfg.vision_block_ap
                if isinstance(getattr(qat_cfg, "vision_block_ap", None), dict)
                else {}
            )
            run_vba = (
                bool(vba_dict)
                and vba_dict.get("enabled", False)
                and model.is_multimodal
            )
            if run_vba:
                if processor is None:
                    logger.warning(
                        "Skipping vision block-AP for model_id=%s because the "
                        "processor could not be loaded.",
                        model.model_id,
                    )
                else:
                    from ..vlm_distillation.config import Stage1AdaRoundConfig
                    from ..vlm_distillation.vision_block_ap import run_vision_block_ap

                    run_vision_block_ap(
                        interface=interface,
                        processor=processor,
                        config=Stage1AdaRoundConfig.from_mapping(vba_dict),
                        device=torch.device(self._config.device),
                    )
                    updated_model = interface.model

            e2e_cfg_dict = qat_cfg.e2e if isinstance(qat_cfg.e2e, dict) else {}
            allow_multimodal_e2e = bool(e2e_cfg_dict.get("allow_multimodal", False))
            run_e2e = bool(e2e_cfg_dict) and (
                not qat_cfg.multimodal or allow_multimodal_e2e
            )
            if run_e2e:
                assert tokenizer is not None, "Tokenizer is required for E2E"
                updated_model = e2e_qp(
                    model=model, tokenizer=tokenizer, config=self._config
                )

            mbq_cfg = qat_cfg.mbq if hasattr(qat_cfg, "mbq") else None
            mbq_enabled = (
                bool(mbq_cfg.enabled)
                if (mbq_cfg is not None and hasattr(mbq_cfg, "enabled"))
                else False
            )
            run_mbq = mbq_cfg is not None and mbq_enabled and model.is_multimodal

            if run_mbq:
                if processor is None:
                    logger.warning(
                        "Skipping multimodal block quantization for model_id=%s "
                        "because processor could not be loaded.",
                        model.model_id,
                    )
                else:
                    updated_model = main_vision(
                        interface=interface,
                        processor=processor,
                        config=self._config,
                    )
            interface.model = updated_model
        finally:
            qat_cfg.target_dtype = original_target_dtype

        if is_main_process():
            # Only remove checkpoint roots after each stage records completion.
            # This preserves resumability if a run exits mid-stage.
            cleanup_roots: list[tuple[str, Path]] = []
            if BLOCK_AP_CHECKPOINT_ENABLED:
                block_root = _block_ap_checkpoint_root(
                    qat_cfg, updated_model, output_dir=str(self._config.output_dir)
                )
                cleanup_roots.append((BLOCK_AP_CHECKPOINT_STAGE, block_root))
            if run_e2e and E2E_CHECKPOINT_ENABLED:
                e2e_config = SimpleNamespace(**e2e_cfg_dict)
                e2e_root = _e2e_checkpoint_root(self._config, e2e_config, updated_model)
                cleanup_roots.append((E2E_CHECKPOINT_STAGE, e2e_root))
            if run_mbq and MBQ_CHECKPOINT_ENABLED:
                dataset_name = getattr(mbq_cfg, "dataset_name", None)
                dataset_label = dataset_name or "<unspecified>"
                mbq_train_size = getattr(mbq_cfg, "train_size", None) or qat_cfg.train_size
                mbq_val_size = getattr(mbq_cfg, "val_size", None) or qat_cfg.val_size
                mbq_root = _mbq_checkpoint_root(
                    output_dir=Path(self._config.output_dir),
                    model=updated_model,
                    dataset_label=dataset_label,
                    train_size=mbq_train_size,
                    val_size=mbq_val_size,
                )
                cleanup_roots.append((MBQ_CHECKPOINT_STAGE, mbq_root))
            for algorithm, root in cleanup_roots:
                manager = CheckpointManager(
                    root=root,
                    algorithm=algorithm,
                    config=self._config,
                    enabled=True,
                    resume=True,
                )
                if not is_stage_completed(manager, algorithm):
                    logger.info(
                        "QAT: preserving checkpoints for stage=%s at %s because stage is not completed.",
                        algorithm,
                        root,
                    )
                    continue
                manager.cleanup_root()
        barrier()

        return interface
