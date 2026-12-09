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

from .main import evaluate_full_precision_model, run_qdq_and_evaluate

__all__ = ["evaluate_full_precision_model", "run_qdq_and_evaluate"]


def __getattr__(name: str):
    if name in __all__:
        from .main import evaluate_full_precision_model, run_qdq_and_evaluate

        exports = {
            "evaluate_full_precision_model": evaluate_full_precision_model,
            "run_qdq_and_evaluate": run_qdq_and_evaluate,
        }
        return exports[name]
    raise AttributeError(name)
