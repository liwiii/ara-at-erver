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

from typing import Iterable, Iterator

import torch
from torch import nn

from GenAIQuant.logger import logger

from ..efficient_qat.quantizer.int_linear_fake import QuantLinear
from ..efficient_qat.utils import set_op_by_name
from .config import QuantSettings


def _iter_named_linears(root: nn.Module, prefix: str = "") -> Iterator[tuple[str, nn.Linear]]:
    for name, module in root.named_modules():
        if isinstance(module, nn.Linear):
            full = f"{prefix}.{name}" if prefix else name
            yield full, module


def wrap_module_with_quant_linears(
    root: nn.Module,
    settings: QuantSettings,
    skip_names: Iterable[str] = (),
) -> list[str]:
    """Replace every ``nn.Linear`` under ``root`` with ``QuantLinear``.

    Skips already-quantised modules. Returns the list of fully-qualified
    submodule names that were wrapped, for logging.

    Refuses a leaf ``nn.Linear`` as ``root``: ``root.named_modules()`` would
    yield ``("", root)``, then ``set_op_by_name(root, "", QuantLinear)`` would
    add a child module under an empty-string name. That produces state_dict
    keys with double dots (e.g. ``lm_head..weight``) which HF cannot match on
    reload -> the original ``lm_head.weight`` ends up MISSING and gets
    re-initialised randomly. Caller must replace leaf Linears at the parent
    level (``parent.lm_head = QuantLinear(parent.lm_head, ...)``).
    """
    if isinstance(root, nn.Linear) and not isinstance(root, QuantLinear):
        raise ValueError(
            "wrap_module_with_quant_linears called with a leaf nn.Linear as "
            "root. This would corrupt the state_dict via an empty-string "
            "child name. Replace the leaf at the parent level instead: "
            "    parent.<attr> = QuantLinear(parent.<attr>, ...)"
        )

    skip = set(skip_names)
    wrapped: list[str] = []

    targets = []
    for name, module in root.named_modules():
        if not isinstance(module, nn.Linear) or isinstance(module, QuantLinear):
            continue
        if name in skip:
            continue
        targets.append((name, module))

    for name, module in targets:
        new_module = QuantLinear(
            module,
            wbits=settings.w_bits,
            group_size=settings.group_size,
            abits=settings.a_bits,
            a_group_size=settings.a_group_size,
            a_symmetric=settings.a_symmetric,
            a_dynamic=settings.a_dynamic,
            a_rounding_mode=getattr(settings, "a_rounding_mode", "banker"),
        )
        set_op_by_name(root, name, new_module)
        wrapped.append(name)

    logger.info("vlm_distillation: wrapped %d Linear modules with QuantLinear", len(wrapped))
    return wrapped


def set_quant_state(root: nn.Module, weight_quant: bool, act_quant: bool | None = None) -> None:
    """Toggle fake-quant on every QuantLinear under ``root``."""
    for module in root.modules():
        if isinstance(module, QuantLinear):
            module.set_quant_state(weight_quant=weight_quant, act_quant=act_quant)


@torch.no_grad()
def bake_quant_into_weights(root: nn.Module) -> None:
    """After training, fold the fake-quant rounding into the underlying weights.

    This collapses the QuantLinear back into something save_pretrained() can
    serialize as standard FP weights (still dequantised, but with the rounded
    values written in place). Real INT packing is left for a separate step.
    """
    for module in root.modules():
        if isinstance(module, QuantLinear):
            module.weight.data = module.weight_quantizer(module.weight.data)


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


def unfreeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = True
    module.train()


def iter_weight_params(root: nn.Module) -> list[nn.Parameter]:
    """Trainable weights inside QuantLinear (excluding scale / zero_point)."""
    params: list[nn.Parameter] = []
    for name, p in root.named_parameters():
        if not p.requires_grad:
            continue
        if "scale" in name or "zero_point" in name:
            continue
        params.append(p)
    return params


def iter_quant_params(root: nn.Module) -> list[nn.Parameter]:
    """Trainable scale / zero_point parameters."""
    params: list[nn.Parameter] = []
    for name, p in root.named_parameters():
        if not p.requires_grad:
            continue
        if "scale" in name or "zero_point" in name:
            params.append(p)
    return params


def count_quant_linears(root: nn.Module) -> int:
    return sum(1 for m in root.modules() if isinstance(m, QuantLinear))
