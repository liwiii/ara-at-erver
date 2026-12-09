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
from torch import nn

from GenAIQuant.logger import logger

from ..efficient_qat.quantizer.int_linear_fake import QuantLinear
from ..efficient_qat.quantizer.quantizer import UniformAffineQuantizer
from .config import AsymmetricClippingConfig


@dataclass
class _ClipResult:
    alpha: float
    beta: float
    error: float


def _reinit_quantizer(quant_linear: QuantLinear) -> None:
    """Recompute scale / zero_point after the weight tensor was clipped."""
    new_quantizer = UniformAffineQuantizer(
        quant_linear.weight_quantizer.n_bits,
        quant_linear.weight_quantizer.group_size,
        weight=quant_linear.weight.data,
    )
    new_quantizer = new_quantizer.to(quant_linear.weight.device)
    quant_linear.weight_quantizer = new_quantizer


def _quantization_error(
    quant_linear: QuantLinear,
    clipped_weight: torch.Tensor,
    sample_inputs: torch.Tensor,
) -> float:
    """L2 distance between quantised and FP outputs on the calibration batch."""
    original_weight = quant_linear.weight.data.clone()
    try:
        quant_linear.weight.data = clipped_weight
        tmp_quantizer = UniformAffineQuantizer(
            quant_linear.weight_quantizer.n_bits,
            quant_linear.weight_quantizer.group_size,
            weight=clipped_weight,
        ).to(clipped_weight.device)
        q_weight = tmp_quantizer(clipped_weight)
        # Output of the quantised linear vs the original FP linear on the same input.
        target_weight = original_weight
        diff = sample_inputs @ q_weight.T - sample_inputs @ target_weight.T
        return float(diff.float().pow(2).mean().item())
    finally:
        quant_linear.weight.data = original_weight


def search_clipping_bounds(
    quant_linear: QuantLinear,
    sample_inputs: torch.Tensor,
    config: AsymmetricClippingConfig,
) -> _ClipResult:
    """Grid-search the negative / positive clipping ratios.

    The grid scans ``alpha in [1 - r, 1]`` (negative side multiplier) and
    ``beta in [1, 1 + r]`` (positive side). For each pair we clip the weight
    tensor, re-fit a quantizer to the clipped tensor, and measure the L2
    output error on the calibration batch.
    """
    weight = quant_linear.weight.data
    w_min = weight.amin().item()
    w_max = weight.amax().item()

    r = max(config.search_range, 1e-3)
    alphas = torch.linspace(1.0 - r, 1.0, steps=max(config.grid_alpha, 1)).tolist()
    betas = torch.linspace(1.0, 1.0 + r, steps=max(config.grid_beta, 1)).tolist()

    best = _ClipResult(alpha=1.0, beta=1.0, error=float("inf"))
    for alpha in alphas:
        for beta in betas:
            lo = alpha * w_min
            hi = beta * w_max
            if lo >= hi:
                continue
            clipped = weight.clamp(min=lo, max=hi)
            err = _quantization_error(quant_linear, clipped, sample_inputs)
            if err < best.error:
                best = _ClipResult(alpha=alpha, beta=beta, error=err)
    return best


def _collect_input_sample(
    parent: nn.Module,
    target_name: str,
    activation_store: dict[str, torch.Tensor],
) -> torch.utils.hooks.RemovableHandle:
    target = dict(parent.named_modules())[target_name]

    def hook(_module, inputs, _outputs):  # noqa: ANN001
        if not inputs:
            return
        sample = inputs[0]
        if isinstance(sample, torch.Tensor):
            activation_store[target_name] = sample.detach().flatten(0, -2)

    return target.register_forward_hook(hook)


@torch.no_grad()
def apply_asymmetric_clipping(
    root: nn.Module,
    calibration_inputs: list[dict[str, torch.Tensor]],
    config: AsymmetricClippingConfig,
    forward_fn: Optional[callable] = None,
) -> None:
    """Run the asymmetric-clipping init across every QuantLinear in ``root``.

    Args:
        root: subgraph whose QuantLinears should be initialised (e.g. the
            language model or the visual tower).
        calibration_inputs: a small list of mini-batch dicts that
            ``forward_fn`` (or ``root``) can consume to produce per-layer
            activations.
        config: AsymmetricClippingConfig.
        forward_fn: optional callable ``(root, batch) -> outputs`` for cases
            where ``root`` is not directly callable on the raw batch.
    """
    if not config.enabled:
        return

    quant_linears: dict[str, QuantLinear] = {
        name: module for name, module in root.named_modules() if isinstance(module, QuantLinear)
    }
    if not quant_linears:
        logger.warning("vlm_distillation.clip: no QuantLinear modules found, skipping")
        return

    logger.info(
        "vlm_distillation.clip: initialising %d QuantLinear layers via asymmetric clipping",
        len(quant_linears),
    )

    activation_store: dict[str, torch.Tensor] = {}
    hooks = [
        _collect_input_sample(root, name, activation_store) for name in quant_linears.keys()
    ]
    try:
        for batch in calibration_inputs[: max(config.num_samples, 1)]:
            if forward_fn is not None:
                forward_fn(root, batch)
            else:
                root(**batch)
    finally:
        for h in hooks:
            h.remove()

    for name, quant_linear in quant_linears.items():
        sample = activation_store.get(name)
        if sample is None or sample.numel() == 0:
            continue
        # Keep memory bounded; we only need a few hundred rows for the search.
        if sample.size(0) > 1024:
            idx = torch.randperm(sample.size(0))[:1024]
            sample = sample[idx]
        sample = sample.to(quant_linear.weight.device, dtype=quant_linear.weight.dtype)

        result = search_clipping_bounds(quant_linear, sample, config)
        if result.error == float("inf"):
            continue

        w_min = quant_linear.weight.data.amin().item()
        w_max = quant_linear.weight.data.amax().item()
        quant_linear.weight.data.clamp_(min=result.alpha * w_min, max=result.beta * w_max)
        _reinit_quantizer(quant_linear)

    logger.info("vlm_distillation.clip: asymmetric clipping initialisation done")
