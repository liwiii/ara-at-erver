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

from torch import nn


class BasePassThrough(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class PassThrough(BasePassThrough):
    pass


class MatMulPassThrough(BasePassThrough):
    pass


class SoftmaxPassThrough(BasePassThrough):
    pass


__all__ = ["MatMulPassThrough", "PassThrough", "SoftmaxPassThrough"]
