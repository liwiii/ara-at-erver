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

from pathlib import Path
from GenAIQuant.config import Config


def apply_cli_overrides(cfg: Config, args) -> Config:
    if getattr(args, "output_dir", None):
        cfg.output_dir = Path(args.output_dir)

    if getattr(args, "device", None):
        cfg.device = args.device

    if getattr(args, "device_map", None):
        if cfg.evaluation is None:
            raise ValueError("--device-map provided but evaluation config is missing")
        cfg.evaluation.device_map = args.device_map
    if getattr(args, "dequantized_model_path", None):
        if cfg.evaluation is None:
            raise ValueError(
                "--dequantized-model-path provided but evaluation config is missing"
            )
        cfg.evaluation.dequantized_model_path = Path(args.dequantized_model_path)
    if getattr(args, "log_samples", None):
        if cfg.evaluation is None:
            raise ValueError("--log-samples provided but evaluation config is missing")
        cfg.evaluation.log_samples = args.log_samples

    if args.limit is not None and args.limit > 0:
        if cfg.evaluation is None:
            raise ValueError("--limit provided but evaluation config is missing")
        cfg.evaluation.limit = args.limit
    return cfg
