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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from ..utils import ModelType


@dataclass
class ArchitectureMeta:
    architecture_class: Type
    model_type: ModelType
    layers: str
    embedding: str  # TOOD: Should be a list
    lm_head: str
    rope: str  # TOOD: Should be a list
    model_norm: str  # TOOD: Should be a list
    base_modules: list[str]
    layers_modules: list[list[str]]
    offline_rotations: dict[str, list[str]]
    online_rotations: dict[str, list[str]]
    layernorm_fuses: dict[str, dict[str, list[str]] | list[str]]
    vision_layers: str | None = None
    vision_embedding: str | None = None
    vision_layers_modules: list[list[str]] | None = None
    language_model_name: str | None = None
    vision_model_name: str | None = None
    vision_merger: str | None = None
    vision_pos_embed: str | None = None
    vision_deepstack_mergers: str | None = None
