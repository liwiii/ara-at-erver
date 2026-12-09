# Copyright (c) 2026 Mengzhao Chen
# Licensed under the MIT License.
# See: https://github.com/OpenGVLab/EfficientQAT/blob/main/quantize/int_linear_fake.py
#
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

import torch
import torch.nn as nn
import torch.nn.functional as F

from .act_quantizer import ActivationQuantizer
from .quantizer import UniformAffineQuantizer


class QuantLinear(nn.Module):
    """
    Quantized Linear that can perform fake-quantized or normal linear ops.
    To activate quantization, use the ``set_quant_state`` function.

    Wraps a standard Linear layer and adds fake quantization of weights via
    ``UniformAffineQuantizer``. During QAT it toggles between quantized and
    full-precision weights via ``set_quant_state``.

    W4A8 support: when ``abits < 16`` an :class:`ActivationQuantizer` is attached
    and applied to the input tensor whenever ``use_act_quant`` is True. The
    activation quantizer runs in per-token dynamic mode (no extra trainable
    params) or with learnable static per-group scales, per the flags below.

    Backward compatible: the activation-quant arguments all default to a no-op
    (``abits=16`` and ``use_act_quant=False``), so existing weight-only callers
    (block_ap / mbq / e2e) behave exactly as before.
    """

    def __init__(
        self,
        org_module: nn.Linear,
        wbits=4,
        group_size=64,
        abits: int = 16,
        a_group_size: int | None = None,
        a_symmetric: bool = True,
        a_dynamic: bool = True,
        a_is_two_power: bool = True,
        a_signed: bool = True,
        a_rounding_mode: str = "banker",
    ):
        """
        Args:
            org_module (nn.Linear): pretrained Linear whose weight/bias are reused.
            wbits (int): weight bit-width (e.g. 4).
            group_size (int): elements per group for group-wise weight quant.
            abits (int): activation bit-width. Use 16 to disable activation quant.
            a_group_size (int | None): group size for activation quant. ``None``
                or ``-1`` means per-token (full last-dim per row).
            a_symmetric (bool): symmetric INT quant for activations if True.
            a_dynamic (bool): compute activation scales dynamically each forward
                if True; else use learnable static per-group scales.
        """
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_parameter("weight", org_module.weight)  # trainable

        if org_module.bias is not None:
            self.register_buffer("bias", org_module.bias)
        else:
            self.bias = None

        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        self.use_weight_quant = False
        self.use_act_quant = False
        self.weight_quantizer = UniformAffineQuantizer(
            wbits, group_size, weight=org_module.weight
        )
        # Always constructed so checkpoints stay compatible even when act-quant
        # is disabled (abits >= 16 -> no-op forward).
        self.act_quantizer = ActivationQuantizer(
            n_bits=abits,
            group_size=a_group_size,
            symmetric=a_symmetric,
            dynamic=a_dynamic,
            is_two_power=a_is_two_power,
            signed=a_signed,
            rounding_mode=a_rounding_mode,
        )
        self.use_temporary_parameter = False

    def forward(self, input: torch.Tensor):
        """
        Forward pass through the quantized (or original) Linear layer.

        Args:
            input (Tensor): The input tensor of shape (batch, seqlen, in_features)

        Returns:
            Tensor: Output after applying (quantized or FP) linear transformation
        """
        if self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias

        if input.dtype != weight.dtype:
            input = input.to(weight.dtype)

        if self.use_act_quant:
            input = self.act_quantizer(input)

        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
        return out

    def set_quant_state(
        self, weight_quant: bool = False, act_quant: bool | None = None
    ):
        """
        Enable/disable weight and (optionally) activation quantization.

        Args:
            weight_quant (bool): use quantized weights if True.
            act_quant (bool | None): if None, leave activation quant untouched;
                else toggle it. The ``ActivationQuantizer`` is a no-op when
                ``abits >= 16`` regardless of this flag.
        """
        self.use_weight_quant = weight_quant
        if act_quant is not None:
            self.use_act_quant = bool(act_quant)
