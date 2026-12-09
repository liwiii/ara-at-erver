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

import re
from functools import reduce
from pathlib import Path
from typing import TYPE_CHECKING, Any, Type

import torch
from platformdirs import user_cache_dir

from .custom_data import load_custom_dataset
from .dataset_utils import DatasetProvider
from .stats_recorder import StatsRecorder

CACHE_DIR = user_cache_dir("GenAIQuant")


if TYPE_CHECKING:
    from pydantic import BaseModel


def print_config(config: BaseModel, name: str | None = None):
    """Print a formatted representation of a configuration object.

    Args:
        config: A Pydantic BaseModel configuration instance to print
    """
    from GenAIQuant.logger import logger

    from .distributed import get_rank, get_world_size

    if get_world_size() > 1 and get_rank() != 0:
        return

    lines: list[str] = []

    def _print_dict(data: dict, indent: int = 0):
        """Recursively build nested dictionary lines with proper indentation."""
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append("  " * indent + f"{key}:")
                _print_dict(value, indent + 1)
            elif isinstance(value, list):
                lines.append("  " * indent + f"{key}:")
                for item in value:
                    if isinstance(item, dict):
                        _print_dict(item, indent + 1)
                    else:
                        lines.append("  " * (indent + 1) + f"- {item}")
            elif isinstance(value, Type):
                lines.append("  " * indent + f"{key}: {value.__name__}")
            else:
                lines.append("  " * indent + f"{key}: {value}")

    lines.append("")
    lines.append("=" * 60)
    lines.append(
        f"{config.__class__.__name__} Configuration"
        if name is None
        else name.capitalize()
    )
    lines.append("=" * 60)
    _print_dict(config.model_dump())
    lines.append("=" * 60)
    lines.append("")
    logger.info("\n".join(lines))


def get_nested_attr(obj: object, attr: str) -> Any:
    return reduce(getattr, attr.split("."), obj)


def normalize_model_id(model_id: str):
    return model_id.replace("/", "--")


def iterative_map_to_device(
    inputs: list[torch.Tensor] | dict[str, torch.Tensor],
    device: str = "cpu",
) -> list[torch.Tensor] | dict[str, torch.Tensor]:
    """
    Move all tensors in the input collection to the specified device.

    Args:
        inputs (Union[List[torch.Tensor], Dict[str, torch.Tensor]]):
            Collection of PyTorch tensors to move to device
        device (str, optional): Target device to move tensors to.
            Defaults to "cpu".
            Can be "cpu", "cuda", "cuda:0", etc.

    Returns:
        list[torch.Tensor] | dict[str, torch.Tensor]:
            Collection of tensors moved to the specified device
            (same type as input)

    Example:
        >>> # With list
        >>> tensors_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]
        >>> gpu_tensors = all_to_device_generic(tensors_list, "cuda")

        >>> # With dictionary
        >>> tensors_dict = {"input": torch.tensor([1, 2, 3]),
                            "target": torch.tensor([4, 5, 6])}
        >>> gpu_tensors = all_to_device_generic(tensors_dict, "cuda")
    """

    if isinstance(inputs, list):
        return [tensor.to(device) for tensor in inputs]
    elif isinstance(inputs, dict):
        return {key: tensor.to(device) for key, tensor in inputs.items()}
    elif isinstance(inputs, tuple):
        return tuple(tensor.to(device) for tensor in inputs)
    else:
        raise TypeError(
            f"Unsupported input type: {type(inputs)}. Expected list or dict."
        )


def recursive_map_to_device(
    inputs: list[Any] | dict[str, Any] | tuple | torch.Tensor,
    device: str = "cpu",
) -> list[torch.Tensor] | dict[str, torch.Tensor] | tuple | torch.Tensor:
    """
    Recursively move all tensors in nested collections to the specified device in-place.

    Args:
        inputs: Collection of PyTorch tensors (can be nested lists/dicts/tuples)
        device (str, optional): Target device to move tensors to. Defaults to "cpu".

    Returns:
        Collection of tensors moved to the specified device (same structure as input)
        Note: Lists and dicts are modified in-place, tuples return new instances.
    """

    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)

    elif isinstance(inputs, dict):
        for key, value in inputs.items():
            inputs[key] = recursive_map_to_device(value, device)
        return inputs

    elif isinstance(inputs, list):
        for i, item in enumerate(inputs):
            inputs[i] = recursive_map_to_device(item, device)
        return inputs

    elif isinstance(inputs, tuple):
        # Tuples are immutable, so we always return a new tuple
        return tuple(recursive_map_to_device(item, device) for item in inputs)

    else:
        # For non-tensor, non-container objects, return as-is
        return inputs


def _sanitize_cache_component(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", value)


def get_calib_cache_path(
    cache_dir: Path,
    model_id: str,
    dataset_name: str,
    num_samples: int,
    seed: int,
    seq_len: int | None,
) -> Path:
    dataset_tag = _sanitize_cache_component(dataset_name)
    model_tag = _sanitize_cache_component(model_id)
    seq_tag = f"seq{seq_len}" if seq_len is not None else "vlm"
    return (
        cache_dir
        / f"calib_{model_tag}_{dataset_tag}_{num_samples}_{seq_tag}_seed{seed}.pt"
    )


__all__ = ["DatasetProvider", "StatsRecorder", "load_custom_dataset"]
