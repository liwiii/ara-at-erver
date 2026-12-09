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

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model Quantization Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the model or model name (from hugging face hub)",
    )
    required.add_argument(
        "--config",
        type=str,
        help="Path to custom config file",
    )

    # Optional arguments
    optional = parser.add_argument_group("optional arguments")
    optional.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skips the QDQ and Evaluation flow",
    )
    optional.add_argument(
        "--skip-quantization",
        action="store_true",
        help="Skips the entire Optimization pipeline -- Useful"
        " for running just evaluation on optimized model",
    )
    optional.add_argument(
        "--evaluate-fp",
        action="store_true",
        help="Evaluates the provided model without running any quantization or QDQ hooks"
        "Should be used to obtain baseline results",
    )
    optional.add_argument("--output-dir", type=str, help="Override output directory")
    optional.add_argument(
        "--device",
        type=str,
        help="Override device in config for quantization (e.g. cpu, cuda, cuda:0)",
    )
    optional.add_argument(
        "--device-map",
        type=str,
        help="Override device_map in config for evaluation (e.g. auto, cuda:0)",
    )
    optional.add_argument(
        "--dequantized-model-path",
        dest="dequantized_model_path",
        type=str,
        help="Use an existing dequantized model for evaluation. Accepts either a prior run output directory or the dequant model directory itself.",
    )
    optional.add_argument(
        "--observatory",
        action="store_true",
        help="Run the Observatory analysis pipeline (weight/activation/quantization analysis)",
    )
    optional.add_argument(
        "--log-samples",
        type=str,
        help="Dump evaluation samples to JSON and Excel. Overrides dataset config (LLM evaluation only).",
    )

    optional.add_argument(
        "--limit",
        type=int,
        help="Limit the number of samples to run. Overrides dataset config (LLM evaluation only).",
    )

    return parser.parse_args()
