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

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from GenAIQuant.logger import logger

from ..efficient_qat.quantizer.int_linear_fake import QuantLinear
from ..efficient_qat.quantizer.quantizer import UniformAffineQuantizer, round_ste
from .asymmetric_clipping import apply_asymmetric_clipping
from .quant_utils import (
    bake_quant_into_weights,
    count_quant_linears,
    freeze_module,
    iter_quant_params,
    iter_weight_params,
    set_quant_state,
    wrap_module_with_quant_linears,
)

WEIGHT_MODES = ("adaround", "scale_weight")


# ---------------------------------------------------------------------------
# AdaRound quantizer (learnable per-weight rounding on top of UAQ).
# ---------------------------------------------------------------------------
class _AdaRoundQuantizer(nn.Module):
    """UAQ + a learnable soft rounding mask (Nagel 2020 AdaRound)."""

    BETA_RANGE = (20.0, 2.0)
    ZETA = 1.1
    GAMMA = -0.1

    def __init__(self, base: UniformAffineQuantizer, weight: torch.Tensor) -> None:
        super().__init__()
        self.n_bits = base.n_bits
        self.qmin = base.qmin
        self.qmax = base.qmax
        self.group_size = base.group_size
        self.scale = nn.Parameter(base.scale.detach().clone())
        self.zero_point = nn.Parameter(base.zero_point.detach().clone())

        with torch.no_grad():
            x = weight.reshape(-1, self.group_size)
            x_floor = (x / self.scale).floor()
            residual = (x / self.scale) - x_floor
            residual = residual.clamp(1e-4, 1.0 - 1e-4)
            alpha = -torch.log((self.ZETA - self.GAMMA) / (residual - self.GAMMA) - 1)
            self.alpha = nn.Parameter(alpha.detach().clone())

        self.beta = self.BETA_RANGE[0]
        self.soft_rounding = True

    def set_beta(self, beta: float) -> None:
        self.beta = beta

    def disable_soft_rounding(self) -> None:
        self.soft_rounding = False

    def _h(self) -> torch.Tensor:
        return (
            torch.sigmoid(self.alpha) * (self.ZETA - self.GAMMA) + self.GAMMA
        ).clamp(0.0, 1.0)

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        dim1, dim2 = x.shape
        x = x.reshape(-1, self.group_size)
        x_floor = (x / self.scale).floor()
        if self.soft_rounding:
            x_int = x_floor + self._h()
        else:
            x_int = x_floor + (self._h() >= 0.5).to(x_floor.dtype)
        x_int = x_int + round_ste(self.zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = (x_int - round_ste(self.zero_point)) * self.scale
        return x_dequant.reshape(dim1, dim2).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fake_quant(x)

    def rounding_loss(self) -> torch.Tensor:
        h = self._h()
        return (1.0 - (2.0 * h - 1.0).abs().pow(self.beta)).sum()


def _install_adaround_quantizers(block: nn.Module) -> list[_AdaRoundQuantizer]:
    adarounders: list[_AdaRoundQuantizer] = []
    for module in block.modules():
        if isinstance(module, QuantLinear):
            ada = _AdaRoundQuantizer(module.weight_quantizer, module.weight.data)
            ada = ada.to(module.weight.device)
            module.weight_quantizer = ada
            adarounders.append(ada)
    return adarounders


# ---------------------------------------------------------------------------
# Generic (args, kwargs) block IO capture / replay -> modality-agnostic.
# ---------------------------------------------------------------------------
@torch.no_grad()
def _capture_block_io_via_hook(
    teacher_root: nn.Module,
    teacher_blocks: nn.ModuleList,
    block_idx: int,
    teacher_calls: list[tuple[tuple, dict]],
) -> tuple[list[tuple[tuple, dict]], list[torch.Tensor]]:
    """Capture each block's full ``(args, kwargs, output)`` on the teacher.

    Runs ``teacher_root(*args, **kwargs)`` once per calibration sample with a
    forward hook on ``teacher_blocks[block_idx]`` so we never need to know the
    block's forward signature at coding time. Architecture-agnostic.
    """
    captured_inputs: list[tuple[tuple, dict]] = []
    captured_outputs: list[torch.Tensor] = []
    block = teacher_blocks[block_idx]

    def _hook(_mod, args, kwargs, output):  # noqa: ANN001
        captured_inputs.append(
            (
                tuple(a.detach() if isinstance(a, torch.Tensor) else a for a in args),
                {
                    k: (v.detach() if isinstance(v, torch.Tensor) else v)
                    for k, v in kwargs.items()
                },
            )
        )
        captured_outputs.append(
            output[0].detach() if isinstance(output, tuple) else output.detach()
        )

    handle = block.register_forward_hook(_hook, with_kwargs=True)
    try:
        for args, kwargs in teacher_calls:
            teacher_root(*args, **kwargs)
    finally:
        handle.remove()
    return captured_inputs, captured_outputs


def _call_block(block: nn.Module, args: tuple, kwargs: dict) -> torch.Tensor:
    out = block(*args, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _io_to_float(ak: tuple[tuple, dict]) -> tuple[tuple, dict]:
    """Cast floating-point tensors in a captured ``(args, kwargs)`` pair to fp32.

    Integer/bool tensors (grid_thw, cu_seqlens, attention masks, ...) are left
    untouched so indexing/meta arguments keep their dtype.
    """
    args, kwargs = ak

    def _f(v):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            return v.float()
        return v

    return tuple(_f(a) for a in args), {k: _f(v) for k, v in kwargs.items()}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
def _cfg(config: Any, name: str, default):
    return getattr(config, name, default)


def run_block_reconstruction(
    *,
    student_blocks: nn.ModuleList,
    teacher_blocks: nn.ModuleList,
    teacher_root: nn.Module,
    teacher_calls: list[tuple[tuple, dict]],
    config: Any,
    device: torch.device,
) -> None:
    """Block-by-block reconstruction over an arbitrary ModuleList of blocks.

    Args:
        student_blocks: blocks to quantise (modified in place).
        teacher_blocks: frozen FP reference blocks (same ModuleList on the teacher).
        teacher_root: the tower/module to run for IO capture (e.g. the visual
            tower, or the language model) whose forward drives ``teacher_blocks``.
        teacher_calls: ``(args, kwargs)`` pairs that, fed to
            ``teacher_root(*args, **kwargs)``, produce one calibration forward
            pass each.
        config: object exposing ``weight_mode``, ``quant`` (QuantSettings),
            ``iterations_per_block``, ``warmup_iterations``, ``learning_rate``,
            ``rounding_weight``, ``quant_lr``, ``weight_lr``,
            ``asymmetric_clipping``.
        device: training device.
    """
    weight_mode = _cfg(config, "weight_mode", "adaround")
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(
            f"block_reconstruct: weight_mode='{weight_mode}' invalid; "
            f"choose one of {WEIGHT_MODES}"
        )

    quant = config.quant
    act_quant = int(getattr(quant, "a_bits", 16)) < 16
    total_iters = max(int(_cfg(config, "iterations_per_block", 200)), 1)
    warmup = max(int(_cfg(config, "warmup_iterations", 0)), 0)
    asym = _cfg(config, "asymmetric_clipping", None)

    logger.info(
        "block_reconstruct: weight_mode=%s, %d blocks, a_quant=%s",
        weight_mode,
        len(student_blocks),
        act_quant,
    )

    freeze_module(teacher_root)


    for block in student_blocks:
        wrap_module_with_quant_linears(block, quant)
    logger.info(
        "block_reconstruct: %d QuantLinear modules across %d blocks",
        count_quant_linears(student_blocks),
        len(student_blocks),
    )

    orig_dtype = next(student_blocks.parameters()).dtype
    student_blocks.float()

    for block_idx, student_block in enumerate(student_blocks):
        student_block.train()
        set_quant_state(student_block, weight_quant=True, act_quant=act_quant)

        captured_inputs, teacher_outputs = _capture_block_io_via_hook(
            teacher_root, teacher_blocks, block_idx, teacher_calls
        )
        if not captured_inputs:
            logger.warning("block_reconstruct: block=%d captured no IO; skipping", block_idx)
            continue

        captured_inputs = [_io_to_float(ak) for ak in captured_inputs]
        teacher_outputs = [t.float() for t in teacher_outputs]

        if asym is not None and getattr(asym, "enabled", False):
            sample_batches = [
                {"_args": ak[0], "_kwargs": ak[1]}
                for ak in captured_inputs[: getattr(asym, "num_samples", 32)]
            ]

            def _run(module: nn.Module, batch: dict) -> None:
                module(*batch["_args"], **batch["_kwargs"])

            apply_asymmetric_clipping(student_block, sample_batches, asym, forward_fn=_run)

        if weight_mode == "adaround":
            _train_block_adaround(
                student_block, captured_inputs, teacher_outputs, config, total_iters, warmup
            )
        else:
            _train_block_scale_weight(
                student_block, captured_inputs, teacher_outputs, config, total_iters
            )

    with torch.no_grad():
        for block in student_blocks:
            for module in block.modules():
                if isinstance(module, QuantLinear) and isinstance(
                    module.weight_quantizer, _AdaRoundQuantizer
                ):
                    ada = module.weight_quantizer
                    module.weight.data = ada(module.weight.data)
                    module.weight_quantizer = UniformAffineQuantizer(
                        ada.n_bits, ada.group_size, weight=module.weight.data
                    ).to(module.weight.device)
        bake_quant_into_weights(student_blocks)
        set_quant_state(student_blocks, weight_quant=False, act_quant=False)
        # Restore the original dtype (we trained in fp32); the baked weights and
        # the reverted UAQ scales follow the cast.
        student_blocks.to(orig_dtype)

    logger.info("block_reconstruct: done (weight_mode=%s)", weight_mode)


def _train_block_adaround(
    student_block, captured_inputs, teacher_outputs, config, total_iters, warmup
) -> None:
    adarounders = _install_adaround_quantizers(student_block)
    params: list[nn.Parameter] = []
    for module in student_block.modules():
        if isinstance(module, _AdaRoundQuantizer):
            params.extend([module.alpha, module.scale, module.zero_point])
    if not params:
        logger.warning("block_reconstruct.adaround: no trainable params; skipping block")
        return

    optimiser = torch.optim.Adam(params, lr=float(_cfg(config, "learning_rate", 1e-3)))
    beta_start, beta_end = _AdaRoundQuantizer.BETA_RANGE
    rounding_weight = float(_cfg(config, "rounding_weight", 0.01))

    for it in range(total_iters):
        idx = it % len(captured_inputs)
        args, kwargs = captured_inputs[idx]
        target = teacher_outputs[idx]
        if it < warmup:
            beta, lambda_round = beta_start, 0.0
        else:
            progress = (it - warmup) / max(total_iters - warmup, 1)
            beta = beta_start + (beta_end - beta_start) * progress
            lambda_round = rounding_weight
        for ada in adarounders:
            ada.set_beta(beta)

        optimiser.zero_grad()
        out = _call_block(student_block, args, kwargs)
        recon = F.mse_loss(out, target)
        rounding = sum(ada.rounding_loss() for ada in adarounders) if adarounders else 0.0
        loss = recon + lambda_round * rounding
        loss.backward()
        optimiser.step()
        if it % max(total_iters // 4, 1) == 0:
            logger.info(
                "block_reconstruct.adaround: it=%d recon=%.6f beta=%.2f",
                it, float(recon.item()), beta,
            )
    for ada in adarounders:
        ada.disable_soft_rounding()


def _train_block_scale_weight(
    student_block, captured_inputs, teacher_outputs, config, total_iters
) -> None:
    """EfficientQAT-style: train the quantizer scale (+ optional weights) on MSE."""
    quant_lr = float(_cfg(config, "quant_lr", 1e-4))
    weight_lr = float(_cfg(config, "weight_lr", 0.0))

    quant_params = iter_quant_params(student_block)
    for p in quant_params:
        p.requires_grad = True
    param_groups = [{"params": quant_params, "lr": quant_lr}]
    if weight_lr > 0:
        weight_params = iter_weight_params(student_block)
        for p in weight_params:
            p.requires_grad = True
        param_groups.append({"params": weight_params, "lr": weight_lr})
    if not quant_params:
        logger.warning("block_reconstruct.scale_weight: no quant params; skipping block")
        return

    optimiser = torch.optim.AdamW(param_groups)
    for it in range(total_iters):
        idx = it % len(captured_inputs)
        args, kwargs = captured_inputs[idx]
        target = teacher_outputs[idx]
        optimiser.zero_grad()
        out = _call_block(student_block, args, kwargs)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimiser.step()
        if it % max(total_iters // 4, 1) == 0:
            logger.info(
                "block_reconstruct.scale_weight: it=%d recon=%.6f", it, float(loss.item())
            )
