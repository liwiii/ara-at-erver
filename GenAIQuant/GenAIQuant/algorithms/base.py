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

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..interfaces import ModuleInterface


class Algorithm(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def forward(self, interface: ModuleInterface, **kwargs) -> ModuleInterface:
        raise NotImplementedError

    @classmethod
    def get_name(cls) -> str:
        return cls.__name__

    @classmethod
    def get_type(cls) -> str:
        if cls.__base__ is not None:
            return cls.__base__.__name__
        return ""
