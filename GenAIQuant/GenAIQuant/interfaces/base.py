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

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

from GenAIQuant.algorithms.outlier_reduction.rotaters import (
    remove_online_rotater_modules,
)
from GenAIQuant.logger import logger
from GenAIQuant.pipeline.pipeline import (
    cleanup_pipeline_checkpoints,
)
from GenAIQuant.utils.constants import (
    BIT_ALLOCATION_FILENAME,
    CHECKPOINT_FOLDER,
    DEQUANT_OUTPUT_DIR,
    ROTATION_MATRICE_FILENAME,
)

def modify_safetensors_permissions(root_dir):
    # Recursively loops through the root directory and all subfolders
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            # Filters for safetensors files
            if filename.endswith('.safetensors'):
                file_path = os.path.join(dirpath, filename)

                # Update the parent folder permissions first
                try:
                    # Folder needs execute permission (755) to be accessible/openable
                    os.chmod(dirpath, 0o755)
                    logger.info(f"Successfully updated folder permissions: {dirpath}")
                except Exception as e:
                    logger.info(f"Failed to update folder permissions for {dirpath}: {e}")

                try:
                    # Updates permissions (rw-r--r--)
                    os.chmod(file_path, 0o644)
                    logger.info(f"Successfully updated permissions: {file_path}")
                except Exception as e:
                    logger.info(f"Failed to update permissions for {file_path}: {e}")

@dataclass
class RotationMatrices:
    vision_R1: Tensor | None = None
    vision_R2: Tensor | None = None
    text_R1: Tensor | None = None
    text_R2: Tensor | None = None


class ModuleInterface(BaseModel):
    """
    This class will act as the interface between the modular algorithms
    in a typical quantization pipeline.
    """

    model: Any
    processor: ProcessorMixin | None
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast | None
    quant_params: dict | None = Field(
        default=None,
        description="Will contain parameters like scale and zero-point/offset.",
    )
    bit_allocation: dict[str, int] | None = Field(
        default=None, description="Will contain bit allocation scheme."
    )
    rotation_matrices: RotationMatrices | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def save(self, output_dir: Path):
        os.makedirs(output_dir, exist_ok=True)

        if self.rotation_matrices is not None:
            rotation_matrices_path = output_dir / ROTATION_MATRICE_FILENAME
            torch.save(asdict(self.rotation_matrices), rotation_matrices_path)

            remove_online_rotater_modules(self.model.model)

        model_dir = output_dir / DEQUANT_OUTPUT_DIR
        logger.info(f"Saving Quantized model with safe_tensors to {output_dir}")
        self.model.model.save_pretrained(model_dir, safe_serialization=True)  # type: ignore

        if self.processor is not None:
            self.processor.save_pretrained(model_dir)

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(model_dir)

        if self.bit_allocation is not None:
            bit_allocation_path = output_dir / BIT_ALLOCATION_FILENAME
            logger.info(f"Saving bit allocation config to {bit_allocation_path}")
            with open(bit_allocation_path, "w") as f:
                json.dump(self.bit_allocation, f)

        logger.info("Updating safetensor files permissions...")
        modify_safetensors_permissions(model_dir)
 
        # if everything was saved sucessfully we can cleanup pipeline checkpoints
        checkpoint_dir = output_dir / CHECKPOINT_FOLDER
        if checkpoint_dir.exists():
            cleanup_pipeline_checkpoints(checkpoint_dir)
