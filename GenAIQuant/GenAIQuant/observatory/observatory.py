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

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from GenAIQuant.logger import logger

from .analyzers.activation import ActivationAnalyzer
from .analyzers.comparison import ComparisonAnalyzer
from .analyzers.quantization import QuantizationAnalyzer
from .analyzers.weight import WeightAnalyzer
from .config import ObservatoryConfig
from .export import export_csv, export_json
from .metrics import ObservatoryReport
from .visualization import generate_pdf

if TYPE_CHECKING:
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils import PreTrainedTokenizer

    from GenAIQuant.config import Config
    from GenAIQuant.model_preparer.model import Model


class Observatory:
    """Orchestrates all observatory analyses, export, and visualization."""

    def __init__(self, model: Model, config: Config):
        self.model = model
        self.config = config
        self.obs_config: ObservatoryConfig = config.observatory or ObservatoryConfig()

    def run(
        self,
        tokenizer: PreTrainedTokenizer | None = None,
        processor: ProcessorMixin | None = None,
        stage_name: str = "",
    ) -> ObservatoryReport:
        """Run observatory analysis.

        Args:
            tokenizer: Tokenizer for activation analysis.
            processor: Processor for multimodal activation analysis.
            stage_name: Pipeline stage label (e.g. "after_ptq"). When set,
                results are written to a stage-specific subdirectory.
        """
        stage_label = stage_name or "standalone"
        logger.info("Observatory: running analysis for stage '%s'", stage_label)

        report = ObservatoryReport(
            model_id=self.model.model_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            stage=stage_label,
        )

        analyses = self.obs_config.analyses

        if "weights" in analyses:
            report.weight_stats = WeightAnalyzer(self.obs_config).analyze(self.model)

        if "activations" in analyses:
            output_stats, input_stats = ActivationAnalyzer(self.obs_config).analyze(
                self.model, tokenizer=tokenizer, processor=processor
            )
            report.activation_stats = output_stats
            report.input_activation_stats = input_stats

        if "quantization" in analyses:
            report.quantization_errors = QuantizationAnalyzer(self.obs_config).analyze(
                self.model,
                w_qconfig=self.config.w_qconfig,
                a_qconfig=self.config.a_qconfig,
                tokenizer=tokenizer,
            )

        if "comparison" in analyses and self.obs_config.comparison_model:
            report.comparisons = self._run_comparison(report)

        # Export
        base_dir = self.obs_config.output_dir or (
            self.config.output_dir / "observatory"
        )
        out_dir = base_dir / stage_label if stage_name else base_dir
        os.makedirs(out_dir, exist_ok=True)

        if self.obs_config.export_json:
            export_json(report, out_dir / "report.json")

        if self.obs_config.export_csv:
            export_csv(report, out_dir)

        if self.obs_config.export_pdf:
            generate_pdf(report, out_dir / "report.pdf")

        logger.info("Observatory: analysis complete. Results in %s", out_dir)
        return report

    def _run_comparison(self, report: ObservatoryReport) -> list:
        from GenAIQuant.model_preparer import ModelPreparer

        assert self.obs_config.comparison_model is not None
        logger.info(
            "Observatory: loading comparison model %s",
            self.obs_config.comparison_model,
        )

        model_b = ModelPreparer(
            model_id=self.obs_config.comparison_model, config=self.config
        ).prepare()

        return ComparisonAnalyzer(self.obs_config).analyze(self.model, model_b)
