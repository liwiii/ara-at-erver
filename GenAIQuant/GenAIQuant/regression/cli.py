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

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

from .config import RegressionSuiteConfig
from .engine import RegressionRunner


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and monitor a regression suite of GenAIQuant pipelines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("suite", type=Path, help="Path to the regression suite YAML/JSON file.")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        help="Override the suite-level concurrency limit.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        help="Override the suite-level polling interval in seconds.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Override the suite output root directory.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        help="Override the default retry count for runs that do not define one.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        help="Override the default retry delay in seconds.",
    )
    return parser


def apply_cli_overrides(
    suite: RegressionSuiteConfig, args: argparse.Namespace
) -> RegressionSuiteConfig:
    if args.max_concurrency is not None:
        suite.max_concurrency = args.max_concurrency
    if args.poll_interval is not None:
        suite.poll_interval_seconds = args.poll_interval
    if args.output_root is not None:
        suite.output_root = args.output_root.resolve()
    if args.max_retries is not None:
        suite.retry_policy.max_retries = args.max_retries
    if args.retry_delay is not None:
        suite.retry_policy.delay_seconds = args.retry_delay
    return suite


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    suite = RegressionSuiteConfig.from_file(args.suite)
    suite = apply_cli_overrides(suite, args)
    runner = RegressionRunner(suite)
    return runner.run()
