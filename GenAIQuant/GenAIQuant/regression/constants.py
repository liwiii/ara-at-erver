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

DEFAULT_TRANSIENT_PATTERNS = [
    "temporary failure",
    "temporarily unavailable",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "connection refused",
    "service unavailable",
    "bad gateway",
    "too many requests",
    "nccl watchdog",
    "broken pipe",
]

DEFAULT_FATAL_PATTERNS = [
    "file not found",
    "filenotfounderror",
    "unsupported file type",
    "valueerror",
    "validationerror",
    "assertionerror",
    "cuda out of memory",
    "outofmemoryerror",
    "module not found",
    "modulenotfounderror",
    "no config file found",
]

RUNTIME_LOG_FILENAME = "runtime_logs.json"
