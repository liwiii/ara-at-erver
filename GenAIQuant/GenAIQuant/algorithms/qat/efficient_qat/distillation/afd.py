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

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


@dataclass
class AFDSelection:

    layer_indices: tuple[int, ...]
    similarities: tuple[float, ...]


def _valid_mask_from_labels(labels: Optional[Tensor]) -> Optional[Tensor]:
    if labels is None:
        return None
    return labels.ne(IGNORE_INDEX)


@torch.no_grad()
def select_afd_layers(
    teacher_hidden_states: Sequence[Tensor],
    k: int,
    labels: Optional[Tensor] = None,
) -> AFDSelection:
    if len(teacher_hidden_states) < 2:
        raise ValueError(
            "AFD: need at least the embedding output + 1 layer to compute "
            f"adjacent-layer similarity; got {len(teacher_hidden_states)} "
            "hidden-state tensors."
        )

    total_layers = len(teacher_hidden_states) - 1
    k_eff = max(1, min(int(k), total_layers))

    valid_mask = _valid_mask_from_labels(labels)
    # Cast mask once; cosine_similarity returns fp32 on fp32 inputs but we
    # promote inside the loop to defend against bf16/fp16 hidden states.
    if valid_mask is not None:
        valid_mask_f = valid_mask.to(torch.float32)
        denom = valid_mask_f.sum().clamp(min=1.0)
    else:
        valid_mask_f = None
        denom = None

    sims: list[tuple[int, float]] = []
    for l in range(1, total_layers + 1):
        cur = teacher_hidden_states[l].float()
        prev = teacher_hidden_states[l - 1].float()
        cos = F.cosine_similarity(cur, prev, dim=-1)  # (B, T)
        if valid_mask_f is not None:
            cos_mean = (cos * valid_mask_f).sum() / denom
        else:
            cos_mean = cos.mean()
        sims.append((l, float(cos_mean.item())))

    # Smallest similarity = most "transformative" layer. Ties broken by
    # the natural layer order, which is what `sorted` does on (sim, l).
    sims_sorted = sorted(sims, key=lambda x: (x[1], x[0]))
    chosen = sorted(sims_sorted[:k_eff], key=lambda x: x[0])
    return AFDSelection(
        layer_indices=tuple(idx for idx, _ in chosen),
        similarities=tuple(sim for _, sim in chosen),
    )


def afd_feature_loss(
    student_hidden_states: Sequence[Tensor],
    teacher_hidden_states: Sequence[Tensor],
    layer_indices: Iterable[int],
    labels: Optional[Tensor] = None,
) -> Tensor:
    if len(student_hidden_states) != len(teacher_hidden_states):
        raise ValueError(
            "AFD: student and teacher must expose the same number of "
            f"hidden states; got student={len(student_hidden_states)} "
            f"teacher={len(teacher_hidden_states)}"
        )

    layer_indices = list(layer_indices)
    if not layer_indices:
        # Use the embedding-output tensor as an anchor to return a real
        # fp32 zero on the right device/dtype, without referencing a
        # student tensor that might not require grad.
        anchor = student_hidden_states[0]
        return anchor.new_zeros((), dtype=torch.float32)

    valid_mask = _valid_mask_from_labels(labels)

    layer_losses: list[Tensor] = []
    for l in layer_indices:
        s = student_hidden_states[l].float()
        t = teacher_hidden_states[l].float()
        if s.shape != t.shape:
            raise ValueError(
                "AFD: shape mismatch between student and teacher at layer "
                f"{l}: student={tuple(s.shape)} teacher={tuple(t.shape)}"
            )
        diff_sq = (s - t).pow(2)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(torch.float32)
            d_size = float(s.shape[-1])
            denom = (m.sum() * d_size).clamp(min=1.0)
            layer_loss = (diff_sq * m).sum() / denom
        else:
            layer_loss = diff_sq.mean()
        layer_losses.append(layer_loss)

    return torch.stack(layer_losses).mean()
