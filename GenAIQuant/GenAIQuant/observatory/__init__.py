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

from .config import ObservatoryConfig, ObservatoryStage
from .metrics import ObservatoryReport

__all__ = [
    "Observatory",
    "ObservatoryConfig",
    "ObservatoryReport",
    "ObservatoryStage",
    "ObservatoryStep",
]


def __getattr__(name: str):
    """Lazy imports to avoid circular dependency with GenAIQuant.config."""
    if name == "Observatory":
        from .observatory import Observatory

        return Observatory
    if name == "ObservatoryStep":
        from .step import ObservatoryStep

        return ObservatoryStep
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
