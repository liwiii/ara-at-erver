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

from __future__ import annotations

from typing import TYPE_CHECKING

from .metas import (
    gemma3_meta,
    llama_meta,
    qwen2_5_vl_meta,
    qwen2_meta,
    qwen3_meta,
    qwen3_vl_meta,
    gemma3_text_meta,
)

if TYPE_CHECKING:
    from .metas.meta import ArchitectureMeta

SUPPORTED_ARCHITECTURES: dict[str, ArchitectureMeta] = {
    "llama": llama_meta,
    "gemma3": gemma3_meta,
    "gemma3_text": gemma3_text_meta,
    "qwen2_5_vl": qwen2_5_vl_meta,
    "qwen2_5_vl_text": qwen2_5_vl_meta,
    "qwen2": qwen2_meta,
    "qwen3": qwen3_meta,
    "qwen3_vl": qwen3_vl_meta,
    "qwen3_vl_text": qwen3_vl_meta,
}