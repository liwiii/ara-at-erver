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

"""Compatibility layer for regression runner public API.

Core logic is split across focused modules:
- config.py: suite/run schema and file loading
- state.py: runtime state dataclasses
- engine.py: orchestration and process lifecycle
- cli.py: command-line argument handling
"""

from .cli import apply_cli_overrides, build_arg_parser, main
from .config import RegressionRunConfig, RegressionSuiteConfig, RetryPolicy
from .engine import RegressionRunner
from .status import FailureCategory, RunStatus

__all__ = [
    "FailureCategory",
    "RegressionRunConfig",
    "RegressionRunner",
    "RegressionSuiteConfig",
    "RetryPolicy",
    "RunStatus",
    "apply_cli_overrides",
    "build_arg_parser",
    "main",
]
