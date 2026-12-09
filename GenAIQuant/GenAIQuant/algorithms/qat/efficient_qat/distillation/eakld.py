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

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


@dataclass
class EAKLDOutput:

    loss: Tensor
    forward_kl: Tensor
    reverse_kl: Tensor
    lam: Tensor
    valid_tokens: Tensor


def _masked_mean(values: Tensor, mask: Optional[Tensor]) -> Tensor:

    if mask is None:
        return values.mean()
    mask_f = mask.to(values.dtype)
    denom = mask_f.sum().clamp(min=1.0)
    return (values * mask_f).sum() / denom


def eakld_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Optional[Tensor] = None,
    k: int = 16,
    temperature: float = 1.0,
    return_components: bool = False,
) -> Tensor | EAKLDOutput:

    if k < 2:
        raise ValueError(f"EAKLD `k` must be >= 2, got {k}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "EAKLD: student and teacher logits must have the same shape; "
            f"got {tuple(student_logits.shape)} vs "
            f"{tuple(teacher_logits.shape)}"
        )

    sl = student_logits.float() / float(temperature)
    tl = teacher_logits.float() / float(temperature)

    log_ps = F.log_softmax(sl, dim=-1)
    log_pt = F.log_softmax(tl, dim=-1)
    pt = log_pt.exp()
    ps = log_ps.exp()

    H_t = -(pt * log_pt).sum(dim=-1)

    log_k = math.log(float(k))

    lam_per_token = torch.clamp(H_t, max=log_k) / log_k

    mask: Optional[Tensor] = None
    if labels is not None:
        if labels.shape != H_t.shape:
            raise ValueError(
                "EAKLD: labels must be (B, T) matching the logits' "
                f"leading dims; got labels={tuple(labels.shape)} vs "
                f"logits-leading={tuple(H_t.shape)}"
            )
        mask = labels.ne(IGNORE_INDEX)

    # KL divergences, summed over vocab, shape (B, T).
    # forward KL: KL(P_T || P_S) = sum_v P_T(v) [log P_T(v) - log P_S(v)]
    fkl_per_token = (pt * (log_pt - log_ps)).sum(dim=-1)
    # reverse KL: KL(P_S || P_T) = sum_v P_S(v) [log P_S(v) - log P_T(v)]
    rkl_per_token = (ps * (log_ps - log_pt)).sum(dim=-1)

    lam = _masked_mean(lam_per_token, mask)
    fkl = _masked_mean(fkl_per_token, mask)
    rkl = _masked_mean(rkl_per_token, mask)

    loss = lam * fkl + (1.0 - lam) * rkl

    if not return_components:
        return loss

    valid_tokens = (
        mask.sum().to(loss.dtype)
        if mask is not None
        else torch.tensor(float(H_t.numel()), device=loss.device, dtype=loss.dtype)
    )
    return EAKLDOutput(
        loss=loss,
        forward_kl=fkl.detach(),
        reverse_kl=rkl.detach(),
        lam=lam.detach(),
        valid_tokens=valid_tokens.detach(),
    )
