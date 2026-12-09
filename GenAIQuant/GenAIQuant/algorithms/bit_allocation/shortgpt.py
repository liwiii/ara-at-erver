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

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from GenAIQuant.logger import logger
from GenAIQuant.utils import get_calib_cache_path, load_custom_dataset
from GenAIQuant.utils.dataset_utils import DatasetProvider
from GenAIQuant.utils.distributed import (
    barrier,
    enable_distributed,
    get_local_rank,
    init_distributed_if_needed,
    is_distributed,
    is_main_process,
)
from GenAIQuant.utils.vlm_calib import (
    build_vlm_calib_dataset,
    resolve_vlm_calibration_dataset,
)

from .base import BitAllocation
from .collect_metrics import collect_metrics

if TYPE_CHECKING:
    from torch import Tensor

    from GenAIQuant.config import Config
    from GenAIQuant.interfaces.base import ModuleInterface
    from GenAIQuant.model_preparer.model import Model


def get_vlm_calib_dataset(
    processor,
    dataset_name: str,
    num_samples: int = 128,
    seed: int = 0,
    split: str = "train",
    oversample_factor: int = 3,
) -> list[dict[str, Tensor]]:
    return build_vlm_calib_dataset(
        processor=processor,
        dataset_name=dataset_name,
        num_samples=num_samples,
        split=split,
        oversample_factor=oversample_factor,
        seed=seed,
        log_prefix="ShortGPT VLM calibration dataset",
    )


def get_calib_dataset(
    tokenizer,
    dataset_name: str,
    num_samples: int,
    split: str,
    seq_len: int,
    seed: int = 0,
) -> list[tuple[torch.Tensor, ...]]:
    valid_keys = {"text", "sentence"}
    dataset_key = None
    dataset_path = Path(dataset_name).expanduser()

    if dataset_path.exists():
        logger.info(
            "ShortGPT calibration dataset: using local path '%s' (split=%s, requested_samples=%d)",
            dataset_path.as_posix(),
            split,
            num_samples,
        )
        dataset = load_custom_dataset(dataset_path, split=split)
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    else:
        logger.info(
            "ShortGPT calibration dataset: using registered dataset '%s' (split=%s, requested_samples=%d)",
            dataset_name,
            split,
            num_samples,
        )
        dataset_provider = DatasetProvider()
        dataset = dataset_provider.get(
            name_or_path=dataset_name, num_samples=num_samples, split=split
        )

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    train_loader = []
    for key_ in valid_keys:
        if key_ in dataset.features:
            dataset_key = key_
            break

    if dataset_key is None:
        raise ValueError(
            f"Invalid key for dataset. A valid key should be from {dataset.features}"
        )

    raw_text = tokenizer("\n\n".join(dataset[dataset_key]), return_tensors="pt")

    if seq_len >= raw_text.input_ids.shape[1]:
        raise ValueError(
            f"Sequence length {seq_len} is too long for input length"
            f" {raw_text.input_ids.shape[1]}"
        )

    rng = random.Random(seed)
    for _ in range(num_samples):
        i = rng.randint(0, raw_text.input_ids.shape[1] - seq_len - 1)
        j = i + seq_len
        inp = raw_text.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        train_loader.append((inp, tar))

    return train_loader


class ShortGpt(BitAllocation):
    """
    Implements a BitAllocation algorithm based on ShortGPT's Block Influence
    metric to allocated bits.

    Bit Allocation adopts the following steps:
        1. Assigns all layers to `config.target_avg_bits`
        2. Creates and loads a dataset for calibration
        3. Add observers to all decoder layers to record block importance
           for each decoder layer
        4. Determines the layers to prune with `config.n_prune_layers` parameter
        5. Sets the bitwidth of layers_to_prune to lowest bit widht from
           `config.bitwidth_options`

    Parameters not part of decoder layers are also set to `config.target_avg_bits`
    """

    def __init__(self, config: Config):
        """
        Initialize the ShortGpt class with configuration settings.

        Args:
            config (Config): Configuration object containing initialization parameters.
                             Expected to have the following attributes:

        Attributes:
            device: Computational device for processing
            output_dir: Directory path for storing output files
            prune_percentage: Percentage of layers to reduce to lowest possible bits
            text_bit_options: Valid bit options for text layers
            vision_bit_options: Valid bit options for vision layers
            default_text_bits: Default bitwidth for text layers
            default_vision_bits: Default bitwidth for vision layers
            cache_dir: Directory path for storing cache

        """

        super().__init__(config)

        self.device = config.device
        self.output_dir = config.output_dir

        self.prune_percentage = self.config.prune_percentage

        # make sure bit options are sorted
        self.text_bit_options = sorted(self.w_qconfig.language.bit_options)
        self.vision_bit_options = sorted(self.w_qconfig.vision.bit_options)

        self.default_text_bits = self.w_qconfig.language.n_bits
        self.default_vision_bits = self.w_qconfig.vision.n_bits

        self.cache_dir = config.output_dir / "bit_allocation_cache"

    def create_default_bit_allocation(
        self,
        model: Model,
    ):
        bit_allocation = {}
        for name, paramter in model.model.named_parameters():
            # only hande weight parameters
            if not name.endswith(".weight"):
                continue

            name = name.replace(".weight", "")

            vision_model_name = model.meta.vision_model_name

            if vision_model_name is not None and vision_model_name in name:
                assert model.is_vision_model(), "Expecting model to be a VLM"
                bits = self.default_vision_bits
            else:
                bits = self.default_text_bits

            bit_allocation[name] = bits

        return bit_allocation

    def find_prunable_layers(
        self, layers: nn.ModuleList, metrics: dict[str, float]
    ) -> list[str]:
        sorted_metrics = sorted(metrics.items(), key=lambda item: item[1])

        num_layers_to_prune = round(len(layers) * self.prune_percentage)

        if num_layers_to_prune > len(layers):
            logger.warning(
                "Number of layers to reduce to low bits is more than number"
                "of layers. Falling back to uniform bit width distribution"
            )
            layers_to_prune = []
        else:
            layers_to_prune = [name for name, _ in sorted_metrics[:num_layers_to_prune]]

        return layers_to_prune

    def update_bit_allocation(
        self,
        bit_allocation: dict[str, int],
        layers_to_prune: list[str],
        bit_options: list[int],
    ) -> dict[str, int]:
        bit_allocation = deepcopy(bit_allocation)

        for prune_layer in layers_to_prune:
            new_bits = bit_options[0]  # pick the smallest option

            new_bit_allocation = {
                layer: new_bits for layer in bit_allocation if prune_layer in layer
            }

            bit_allocation.update(new_bit_allocation)

        return bit_allocation

    def load_or_build_calib(
        self,
        build_fn,
        cache_file: Path | None,
        *,
        distributed: bool,
        main_process: bool,
    ):
        if cache_file is None:
            return build_fn()

        if distributed:
            # In multi-GPU runs, only the main rank builds/caches; others wait/load.
            if main_process:
                if cache_file.exists():
                    logger.info(
                        f"Loading cached calibration data from {cache_file.as_posix()}"
                    )
                    data = torch.load(cache_file)
                else:
                    data = build_fn()
                    torch.save(data, cache_file)

            barrier()

            if not main_process:
                data = torch.load(cache_file)

            return data

        if cache_file.exists():
            logger.info(
                "Loading cached calibration data from %s", cache_file.as_posix()
            )
            return torch.load(cache_file)

        data = build_fn()
        torch.save(data, cache_file)
        return data

    def get_calibration_dataloader(
        self,
        interface: ModuleInterface,
    ):
        model = interface.model

        distributed = is_distributed()
        main_process = (not distributed) or is_main_process()

        cache_file_path: Path | None = None

        if model.is_vision_model():
            logger.info(f"Loading processor for {model.model_id}")
            processor = interface.processor

            vlm_dataset_name = resolve_vlm_calibration_dataset(self.config.dataset_name)
            if vlm_dataset_name != self.config.dataset_name:
                logger.info(
                    "ShortGPT VLM calibration dataset: using default '%s' because "
                    "bit_allocation.dataset_name='%s' is not a local path",
                    vlm_dataset_name,
                    self.config.dataset_name,
                )

            logger.info(f"Getting calibration data from {vlm_dataset_name}")

            if self.config.cache_calibration_data:
                cache_file_path = get_calib_cache_path(
                    self.cache_dir,
                    model_id=model.model_id,
                    dataset_name=vlm_dataset_name,
                    num_samples=self.config.num_samples,
                    seed=self.config.seed,
                    seq_len=None,
                )

            calib_dataloader = self.load_or_build_calib(
                lambda: get_vlm_calib_dataset(
                    processor,
                    dataset_name=vlm_dataset_name,
                    num_samples=self.config.num_samples,
                    seed=self.config.seed,
                ),
                cache_file_path,
                distributed=distributed,
                main_process=main_process,
            )

        else:
            logger.info(f"Loading tokenizer for {model.model_id}")

            tokenizer = interface.tokenizer

            logger.info(f"Getting calibration data from {self.config.dataset_name}")

            if self.config.cache_calibration_data:
                cache_file_path = get_calib_cache_path(
                    self.cache_dir,
                    model_id=model.model_id,
                    dataset_name=self.config.dataset_name,
                    num_samples=self.config.num_samples,
                    seed=self.config.seed,
                    seq_len=self.config.seq_len,
                )

            calib_dataloader = self.load_or_build_calib(
                lambda: get_calib_dataset(
                    tokenizer=tokenizer,
                    dataset_name=self.config.dataset_name,
                    num_samples=self.config.num_samples,
                    split="train",
                    seq_len=self.config.seq_len,
                    seed=self.config.seed,
                ),
                cache_file_path,
                distributed=distributed,
                main_process=main_process,
            )

        return calib_dataloader

    def forward(self, interface: ModuleInterface, **kwargs):
        """
        Perform bit allocation for model layers based on their importance.

        Args:
            interface (ModelInterface): Interface containing the model to be quantized

        Returns:
            ModelInterface: Updated interface with bit allocation information

        Key steps:
        - Uses calibration dataset to measure layer importance
        - Sorts layers by their metrics
        - Reduces bitwidth for the least important layers
        - Sets default bitwidth for other layers
        - Handles edge cases like insufficient layers to prune

        Logs:
        - Debug: Layer importance metrics
        - Info: Final bit allocation
        - Warning: If requested pruning exceeds total layers
        """

        model: Model = interface.model

        enable_distributed()
        init_distributed_if_needed()
        distributed = is_distributed()
        main_process = (not distributed) or is_main_process()
        local_rank = get_local_rank()

        if distributed and torch.cuda.is_available() and self.device != "cpu":
            # Pin each rank to its local GPU when running distributed.
            self.device = f"cuda:{local_rank}"

        if distributed and not self.config.cache_calibration_data:
            self.config.cache_calibration_data = True
            logger.warning(
                "Caching calibration data is required for multi-gpu support"
                "-- Setting `cache_calibration_data` to True"
            )

        if self.config.cache_calibration_data:
            if main_process:
                self.cache_dir.mkdir(parents=True, exist_ok=True)

            if distributed:
                # Ensure cache dir exists before non-main ranks read/write.
                barrier()

        elif distributed and main_process:
            logger.warning(
                "Calibration caching disabled; each rank will build its own dataset."
            )

        calib_dataloader = self.get_calibration_dataloader(interface)
        assert calib_dataloader is not None

        if self.device != "cpu":
            model.gpu()

        metrics = collect_metrics(
            model, calib_dataloader, is_vision_enabled=self.config.is_vision_enabled()
        )

        bit_allocation = self.create_default_bit_allocation(model)

        if self.config.is_vision_enabled() and model.is_vision_model():
            assert isinstance(model.vision_layers, torch.nn.ModuleList), (
                "Assuming vision layers are not None and encoded as `ModuleList`"
            )

            layers_to_prune = self.find_prunable_layers(
                model.vision_layers, metrics.vision
            )

            bit_allocation = self.update_bit_allocation(
                bit_allocation, layers_to_prune, self.vision_bit_options
            )

        layers_to_prune = self.find_prunable_layers(model.layers, metrics.text)
        bit_allocation = self.update_bit_allocation(
            bit_allocation, layers_to_prune, self.text_bit_options
        )

        interface.bit_allocation = bit_allocation
        model.cpu()

        return interface
