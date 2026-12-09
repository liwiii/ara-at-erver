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

from typing import TYPE_CHECKING

from GenAIQuant.algorithms.base import Algorithm
from GenAIQuant.logger import logger

from .config import ObservatoryConfig

if TYPE_CHECKING:
    from GenAIQuant.config import Config
    from GenAIQuant.interfaces.base import ModuleInterface


class ObservatoryStep(Algorithm):
    """Pipeline-pluggable observatory snapshot.

    Insert into the quantization pipeline at any position. Runs the
    configured analyses, writes results to a stage-specific subdirectory
    under the observatory output directory, and returns the interface
    unchanged.

    Usage in config YAML::

        observatory:
          analyses: [weights, quantization]
          stages:
            - before_outlier_reduction
            - after_ptq
    """

    def __init__(self, config: Config, stage_name: str):
        super().__init__()
        self.full_config = config
        self.obs_config: ObservatoryConfig = config.observatory or ObservatoryConfig()
        self.stage_name = stage_name

    def forward(self, interface: ModuleInterface, **kwargs) -> ModuleInterface:
        from .observatory import Observatory

        logger.info("Observatory pipeline step: running '%s' snapshot", self.stage_name)

        observatory = Observatory(model=interface.model, config=self.full_config)
        observatory.run(
            tokenizer=interface.tokenizer,
            processor=interface.processor,
            stage_name=self.stage_name,
        )

        # Pass-through: observatory is read-only on the model
        return interface

    @classmethod
    def get_name(cls) -> str:
        return "ObservatoryStep"
