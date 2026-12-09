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

from typing import Optional

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from GenAIQuant.logger import logger
from GenAIQuant.utils.dtype import parse_dtype


def load_teacher(
    model_id: str,
    *,
    dtype: torch.dtype | str | None = None,
    device: str | torch.device | None = None,
    trust_remote_code: bool = True,
) -> nn.Module:
    resolved_dtype = parse_dtype(dtype) if isinstance(dtype, str) else dtype
    if resolved_dtype is None and isinstance(device, str) and device.startswith("cpu"):
        resolved_dtype = torch.float32

    logger.info(
        "Distill: loading FP teacher model_id=%s dtype=%s device=%s",
        model_id,
        resolved_dtype,
        device,
    )

    kwargs = {"trust_remote_code": trust_remote_code}
    if resolved_dtype is not None:
        kwargs["torch_dtype"] = resolved_dtype

    try:
        from transformers import AutoModelForImageTextToText  # type: ignore

        teacher = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        logger.info("Distill: loaded teacher via AutoModelForImageTextToText (VLM)")
    except (ImportError, ValueError, OSError) as vlm_exc:
        logger.debug(
            "Distill: AutoModelForImageTextToText not applicable (%s); "
            "falling back to AutoModelForCausalLM",
            vlm_exc,
        )
        teacher = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    if device is not None:
        teacher.to(device)

    return teacher


@torch.no_grad()
def teacher_forward(
    teacher: nn.Module,
    inputs: dict,
    *,
    want_hidden_states: bool,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, ...]]]:

    teacher_inputs = {
        k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")
    }
    outputs = teacher(
        **teacher_inputs,
        output_hidden_states=want_hidden_states,
        use_cache=False,
        return_dict=True,
    )
    return outputs.logits, (outputs.hidden_states if want_hidden_states else None)
