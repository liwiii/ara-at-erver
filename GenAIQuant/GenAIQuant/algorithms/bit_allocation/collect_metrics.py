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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

from GenAIQuant.config.constants import Modalities
from GenAIQuant.logger import logger
from GenAIQuant.model_preparer.utils import ModelType
from GenAIQuant.utils.distributed import (
    all_reduce,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
)

if TYPE_CHECKING:
    import torch

    from ...model_preparer import Model


class ObserverException(Exception):
    pass


@dataclass
class Metrics:
    text: dict[str, float]
    vision: dict[str, float]
    audio: dict[str, float]

    @staticmethod
    def new():
        return Metrics({}, {}, {})


class BaseObserver:
    """
    Abstract base class for observing module activations during model inference.

    Provides a framework for creating hooks that monitor module inputs and outputs
    with enable/disable functionality.

    Subclasses can implement pre_forward_hook and post_forward_hook methods.
    """

    def __init__(self, module_name: str, modality: Modalities = Modalities.TEXT):
        self.name = module_name
        self.modality = modality
        self.observer_enabled = False

    def pre_forward_hook(self, module, inputs: tuple[torch.Tensor, ...]):
        raise NotImplementedError

    def post_forward_hook(
        self,
        module,
        inputs: tuple[torch.Tensor, ...],
        outputs: tuple[torch.Tensor, ...],
    ):
        raise NotImplementedError

    def enable(self):
        self.observer_enabled = True
        return self

    def disable(self):
        self.observer_enabled = False
        return self


def compute_block_influence(
    input_hidden_state: torch.Tensor,
    output_hidden_state: torch.Tensor,
    angular=False,
) -> torch.Tensor:
    """
    Calculate the influence of a block by measuring the similarity between
    input and output hidden states.

    Args:
        input_hidden_state
        output_hidden_state
        angular: If True, use angular distance instead of cosine similarity

    Returns:
        float: Influence score (lower means less important)
    """
    d = input_hidden_state.shape[-1]
    input_hidden_state = input_hidden_state.reshape(-1, d)
    output_hidden_state = output_hidden_state.reshape(-1, d)

    norm_input = input_hidden_state.norm(dim=-1, keepdim=True)
    norm_output = output_hidden_state.norm(dim=-1, keepdim=True)

    sim = (input_hidden_state @ output_hidden_state.T) / (norm_input * norm_output)
    sim = sim.diagonal().nan_to_num(nan=0.5)

    if angular:
        return torch.arccos(sim) / torch.pi

    return 1 - sim


class BlockInfluenceObserver(BaseObserver):
    """
    Observer for measuring block influence during model inference.

    Computes the cumulative influence of a module by analyzing input and output tensors.
    Extends BaseObserver with block-level metric collection.

    Attributes:
        block_influence (float): Cumulative measure of module's computational
        significance
    """

    def __init__(self, module_name: str, modality: Modalities = Modalities.TEXT):
        super().__init__(module_name, modality)
        self.total_block_influence = 0
        self.block_influence: float = 0
        self.sample_count = 0

    def post_forward_hook(
        self,
        module,
        inputs: tuple[torch.Tensor, ...],
        outputs: tuple[torch.Tensor, ...],
    ):
        self.sample_count += 1

        if not self.observer_enabled:
            return

        hidden_in = inputs[0].detach()
        hidden_out = outputs[0].detach()

        self.total_block_influence += (
            compute_block_influence(hidden_in, hidden_out).mean().cpu().item()
        )
        self.block_influence = self.total_block_influence / self.sample_count


def collect_metrics(
    model: Model,
    calib_loader: list[tuple[torch.Tensor, ...]],
    is_vision_enabled: bool = False,
) -> Metrics:
    """
    Collect computational influence metrics for model layers using calibration data.

    Runs a forward pass on the calibration dataset, measuring each layer's
    computational significance using BlockInfluenceObserver.

    Args:
        model (Model): Model to analyze
        calib_loader (list[tuple[torch.Tensor, ...]]): Calibration dataset
        is_vision_enabled (bool): Whether to compute importance of vision layers

    Returns:
        dict[str, float]: Layer-wise block influence metrics
    """

    observers = {}

    # add observers
    hooks = []
    observers: dict[str, BlockInfluenceObserver] = {}

    logger.info("Registering Observers as forward hooks")

    for i, layer in enumerate(model.layers):
        layer_name = f"{model.meta.layers}.{i}"
        observer = BlockInfluenceObserver(module_name=layer_name).enable()
        hooks.append(layer.register_forward_hook(observer.post_forward_hook))
        observers[layer_name] = observer

    if is_vision_enabled and model.is_vision_model():
        assert model.vision_layers is not None
        for i, layer in enumerate(model.vision_layers):
            layer_name = f"{model.meta.vision_layers}.{i}"
            observer = BlockInfluenceObserver(
                module_name=layer_name, modality=Modalities.VISION
            ).enable()
            hooks.append(layer.register_forward_hook(observer.post_forward_hook))
            observers[layer_name] = observer

    input_device = next(model.model.parameters()).device

    logger.info("Running forward pass on calibration dataset to collect statistics")

    distributed = is_distributed()
    rank = get_rank() if distributed else 0
    world_size = get_world_size() if distributed else 1

    with torch.no_grad():
        for idx in tqdm(
            range(rank, len(calib_loader), world_size),
            desc=f"Collecting Statistics (rank {rank})",
            disable=distributed and not is_main_process(),
        ):
            batch = calib_loader[idx]
            if model.meta.model_type == ModelType.LLM:
                model.model(batch[0].to(input_device))
            else:
                input_kwargs = {
                    key: value.to(device=input_device) for key, value in batch.items()
                }
                model.model(**input_kwargs)

    for hook in hooks:
        hook.remove()

    logger.info("Computing RMS on collected data")

    torch.cuda.empty_cache()

    metrics: dict[str, float] = {}

    metrics = Metrics.new()

    if distributed and world_size > 1:
        reduce_device = torch.device("cpu")
        if (
            torch.cuda.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_backend() == "nccl"
        ):
            reduce_device = input_device

        for layer, observer in observers.items():
            total = torch.tensor(
                observer.total_block_influence,
                device=reduce_device,
                dtype=torch.float32,
            )
            count = torch.tensor(
                float(observer.sample_count), device=reduce_device, dtype=torch.float32
            )
            total = all_reduce(total)
            count = all_reduce(count)

            layer_modality = observer.modality
            modality_dict = getattr(metrics, layer_modality)
            modality_dict[layer] = (
                (total / count).item() if count.item() > 0 else float("nan")
            )

    else:
        for layer, observer in observers.items():
            layer_modality = observer.modality
            modality_dict = getattr(metrics, layer_modality)
            modality_dict[layer] = observer.block_influence

    return metrics
