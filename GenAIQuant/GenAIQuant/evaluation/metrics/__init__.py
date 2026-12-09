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

from .lmeval import LMEval
from .perplexity import Perplexity

__all__ = ["LMEval", "Perplexity", "VLMEval"]


def __getattr__(name: str):
    if name == "VLMEval":
        from .vlmevalkit.vlmevalkit import VLMEval

        return VLMEval
    raise AttributeError(name)
