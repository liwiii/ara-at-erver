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

from .gemma3 import gemma3_meta, gemma3_text_meta
from .llama import llama_meta
from .meta import ArchitectureMeta
from .qwen2 import qwen2_meta
from .qwen2_5_vl import qwen2_5_vl_meta
from .qwen3 import qwen3_meta
from .qwen3_vl import qwen3_vl_meta

__all__ = [
    "ArchitectureMeta",
    "gemma3_meta",
    "gemma3_text_meta",
    "llama_meta",
    "qwen2_5_vl_meta",
    "qwen2_meta",
    "qwen3_meta",
    "qwen3_vl_meta",
]
