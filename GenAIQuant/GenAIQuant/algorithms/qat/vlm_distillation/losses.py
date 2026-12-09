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
from typing import Optional

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


@dataclass
class DistillLossOutput:
    total: torch.Tensor
    forward_kl: torch.Tensor
    reverse_kl: torch.Tensor
    task_ce: torch.Tensor
    gamma: float


def _valid_token_mask(labels: Optional[torch.Tensor], shape: tuple[int, int]) -> torch.Tensor:
    if labels is None:
        return torch.ones(shape, dtype=torch.bool)
    return labels != IGNORE_INDEX


def forward_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL(P_T || P_S): teacher anchors the student to its full distribution."""
    teacher_log_p = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_log_p = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_p = teacher_log_p.exp()
    # per-token KL summed over vocab
    kl = (teacher_p * (teacher_log_p - student_log_p)).sum(dim=-1)
    mask = _valid_token_mask(labels, kl.shape).to(kl.device)
    if mask.any():
        kl = kl[mask]
    return kl.mean() * (temperature ** 2)


def reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL(P_S || P_T): student focuses on the teacher's high-confidence modes."""
    student_log_p = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_log_p = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_p = student_log_p.exp()
    kl = (student_p * (student_log_p - teacher_log_p)).sum(dim=-1)
    mask = _valid_token_mask(labels, kl.shape).to(kl.device)
    if mask.any():
        kl = kl[mask]
    return kl.mean() * (temperature ** 2)


@torch.no_grad()
def teacher_confidence_gamma(
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor],
) -> float:
    """Estimate gamma from the teacher's average top-1 probability on labelled tokens.

    Implements SPEED-Q eq. 6: gamma = E[ p_t(y | x, y_<i) ] averaged over the
    valid label positions in this mini-batch.

    Returns a Python float in (0, 1).
    """
    if labels is None:
        # Fall back to averaging max-prob across all positions.
        probs = F.softmax(teacher_logits, dim=-1)
        return float(probs.amax(dim=-1).mean().clamp(1e-4, 1.0 - 1e-4).item())

    valid = labels != IGNORE_INDEX
    if not valid.any():
        return 0.5

    log_probs = F.log_softmax(teacher_logits, dim=-1)
    safe_labels = labels.clone()
    safe_labels[~valid] = 0
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    confidence = gathered[valid].exp().mean()
    return float(confidence.clamp(1e-4, 1.0 - 1e-4).item())


def adaptive_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor],
    gamma: float,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L_distill = gamma * KL(P_T || P_S) + (1 - gamma) * KL(P_S || P_T).

    The mixing follows SPEED-Q's intuition: when the teacher is highly
    confident (gamma close to 1) we use forward KL so the student spreads
    mass across the whole vocabulary; when the teacher is uncertain we use
    reverse KL so the student locks onto the dominant modes.
    """
    fkl = forward_kl(student_logits, teacher_logits, labels, temperature=temperature)
    rkl = reverse_kl(student_logits, teacher_logits, labels, temperature=temperature)
    total = gamma * fkl + (1.0 - gamma) * rkl
    return total, fkl, rkl


def task_ce_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Standard causal-LM cross-entropy on the labelled positions."""
    vocab = student_logits.size(-1)
    loss = F.cross_entropy(
        student_logits.reshape(-1, vocab),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="mean",
    )
    return loss


def symmetric_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Symmetric KL: 0.5 * (forward + reverse). Also known as a JSD-style anchor."""
    fkl = forward_kl(student_logits, teacher_logits, labels, temperature=temperature)
    rkl = reverse_kl(student_logits, teacher_logits, labels, temperature=temperature)
    return 0.5 * (fkl + rkl)


def hinton_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 4.0,
) -> torch.Tensor:
    """Classic Hinton soft-target KL: KL(softmax(t/T) || softmax(s/T)) * T^2.

    Hinton's KD uses a high temperature (often 4.0) to smear the softmax so the
    student picks up dark-knowledge from the teacher's non-argmax probabilities.
    Functionally this is ``forward_kl`` with a tuned default temperature.
    """
    return forward_kl(student_logits, teacher_logits, labels, temperature=temperature)


def mse_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,  # noqa: ARG001 - kept for dispatcher uniformity
) -> torch.Tensor:
    """Plain L2 between the (unscaled) logits.

    No softmax, so it is not invariant to logit shift; useful when teacher and
    student share the exact vocabulary and you want a slightly stiffer
    objective than KL.
    """
    diff = (student_logits.float() - teacher_logits.float()).pow(2).mean(dim=-1)
    mask = _valid_token_mask(labels, diff.shape).to(diff.device)
    if mask.any():
        diff = diff[mask]
    return diff.mean()


def jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Jensen-Shannon Divergence: bounded, symmetric variant of KL.

    JSD(p, q) = 0.5 * (KL(p || m) + KL(q || m)) with m = (p+q)/2.
    Returns a finite value even when the two distributions have disjoint
    support, unlike forward / reverse KL.
    """
    t_log = F.log_softmax(teacher_logits / temperature, dim=-1)
    s_log = F.log_softmax(student_logits / temperature, dim=-1)
    p = t_log.exp()
    q = s_log.exp()
    m = 0.5 * (p + q)
    log_m = m.clamp_min(1e-12).log()
    kl_pm = (p * (t_log - log_m)).sum(dim=-1)
    kl_qm = (q * (s_log - log_m)).sum(dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    mask = _valid_token_mask(labels, jsd.shape).to(jsd.device)
    if mask.any():
        jsd = jsd[mask]
    return jsd.mean() * (temperature ** 2)


# ---------------------------------------------------------------------------
# Dispatcher: pick the distillation flavour from a string.
# ---------------------------------------------------------------------------

DISTILL_METHODS = (
    "adaptive_kl",   # SPEED-Q: gamma * fkl + (1 - gamma) * rkl
    "forward_kl",    # KL(P_T || P_S)
    "reverse_kl",    # KL(P_S || P_T)
    "symmetric_kl",  # 0.5 * (fkl + rkl)
    "hinton",        # high-T forward KL (default T=4)
    "mse_logits",    # L2 between raw logits
    "jsd",           # Jensen-Shannon divergence
)


def compute_distill_loss(
    method: str,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor],
    *,
    gamma: float = 0.5,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a distillation loss by name.

    Returns ``(total, forward_kl_component, reverse_kl_component)`` so the
    training loop can log both KL directions even when the method does not
    use them directly. For non-KL methods (mse, jsd) the components are the
    same value as ``total`` and are provided just for logging uniformity.
    """
    method = method.lower()
    if method == "adaptive_kl":
        total, fkl, rkl = adaptive_distill_loss(
            student_logits, teacher_logits, labels, gamma=gamma, temperature=temperature
        )
        return total, fkl, rkl
    if method == "forward_kl":
        fkl = forward_kl(student_logits, teacher_logits, labels, temperature=temperature)
        rkl = reverse_kl(student_logits, teacher_logits, labels, temperature=temperature).detach()
        return fkl, fkl.detach(), rkl
    if method == "reverse_kl":
        rkl = reverse_kl(student_logits, teacher_logits, labels, temperature=temperature)
        fkl = forward_kl(student_logits, teacher_logits, labels, temperature=temperature).detach()
        return rkl, fkl, rkl.detach()
    if method == "symmetric_kl":
        total = symmetric_kl(student_logits, teacher_logits, labels, temperature=temperature)
        fkl = forward_kl(student_logits, teacher_logits, labels, temperature=temperature).detach()
        rkl = reverse_kl(student_logits, teacher_logits, labels, temperature=temperature).detach()
        return total, fkl, rkl
    if method == "hinton":
        # Hinton convention: high T, divide by T^2 once already applied inside forward_kl.
        total = hinton_kl(student_logits, teacher_logits, labels, temperature=temperature)
        return total, total.detach(), total.detach()
    if method == "mse_logits":
        total = mse_logits(student_logits, teacher_logits, labels)
        return total, total.detach(), total.detach()
    if method == "jsd":
        total = jsd_loss(student_logits, teacher_logits, labels, temperature=temperature)
        return total, total.detach(), total.detach()
    raise ValueError(
        f"Unknown distillation method '{method}'. "
        f"Valid choices: {', '.join(DISTILL_METHODS)}"
    )


def combine_distill_and_task(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor],
    *,
    distill_weight: float,
    task_weight: float,
    gamma: float,
    temperature: float = 1.0,
    method: str = "adaptive_kl",
) -> DistillLossOutput:
    """Multi-loss combiner used by Stage 3.

    Returns a dataclass with the total loss and the components so the training
    loop can log them without recomputing. ``method`` selects which
    distillation flavour to use (see ``DISTILL_METHODS``).
    """
    distill_total, fkl, rkl = compute_distill_loss(
        method,
        student_logits,
        teacher_logits,
        labels,
        gamma=gamma,
        temperature=temperature,
    )

    if labels is not None and task_weight > 0.0:
        ce = task_ce_loss(student_logits, labels)
    else:
        ce = torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)

    total = distill_weight * distill_total + task_weight * ce
    return DistillLossOutput(
        total=total,
        forward_kl=fkl.detach(),
        reverse_kl=rkl.detach(),
        task_ce=ce.detach(),
        gamma=gamma,
    )


def feature_mse_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MSE over the valid token positions; used by AFD-style feature distill."""
    if student_features.shape != teacher_features.shape:
        raise ValueError(
            "Student and teacher features must share shape; got "
            f"{tuple(student_features.shape)} vs {tuple(teacher_features.shape)}"
        )
    diff = (student_features - teacher_features).float().pow(2).mean(dim=-1)
    mask = _valid_token_mask(labels, diff.shape).to(diff.device)
    if mask.any():
        diff = diff[mask]
    return diff.mean()


@torch.no_grad()
def select_distinctive_layers(
    teacher_hidden_states: tuple[torch.Tensor, ...],
    k: int,
) -> tuple[int, ...]:
    """Pick the k layers with the lowest adjacent-layer cosine similarity.

    These are the layers where the teacher's representation changes the most,
    so they carry the largest amount of information to transfer.
    """
    if not teacher_hidden_states:
        return ()
    sims: list[float] = []
    for i in range(len(teacher_hidden_states) - 1):
        a = teacher_hidden_states[i].float()
        b = teacher_hidden_states[i + 1].float()
        cos = F.cosine_similarity(a.flatten(0, -2), b.flatten(0, -2), dim=-1).mean()
        sims.append(float(cos.item()))
    if not sims:
        return ()
    order = sorted(range(len(sims)), key=lambda j: sims[j])[:k]
    return tuple(sorted(order))
