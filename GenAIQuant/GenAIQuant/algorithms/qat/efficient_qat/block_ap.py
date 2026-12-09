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

import copy
import gc
import math
import os
import shutil
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from GenAIQuant.checkpointing.manager import StageStatus
from GenAIQuant.logger import logger

from ....utils.distributed import (
    all_reduce_mean,
    barrier,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed_if_needed,
    is_distributed,
    is_main_process,
)
from .checkpointing import (
    CheckpointManager,
    capture_rng_state,
    restore_rng_state,
    sanitize_checkpoint_component,
)
from .datautils_block import BlockTrainDataset
from .quantizer import int_linear_real
from .quantizer.int_linear_fake import QuantLinear
from .utils import (
    NativeScalerWithGradNormCount,
    get_named_linears,
    quant_inplace,
    quant_parameters,
    set_op_by_name,
    set_quant_parameters,
    set_quant_state,
    set_weight_parameters,
    trainable_parameters,
    weight_parameters,
)


def _shard_indices(
    total: int, world_size: int, rank: int, drop_remainder: bool = True
) -> tuple[int, int]:
    # Split a global batch range into per-rank shards for multi-GPU runs.
    if world_size <= 1 or total <= 0:
        return 0, total
    if total < world_size:
        return 0, total
    if drop_remainder:
        total = (total // world_size) * world_size
        if total == 0:
            return 0, 0
        base = total // world_size
        start = rank * base
        end = start + base
        return start, end
    base = total // world_size
    remainder = total % world_size
    start = rank * base + min(rank, remainder)
    end = start + base + (1 if rank < remainder else 0)
    return start, min(end, total)


_DEFAULT_PAD_KEYS = {"input_ids": lambda pad_id: pad_id}
_NO_PAD_KEYS = {
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "second_per_grid_ts",
}

CHECKPOINT_ENABLED = True
CHECKPOINT_RESUME = True
CHECKPOINT_ROOT_DIRNAME = "checkpoints/block_ap"
CHECKPOINT_STAGE = "block_ap"
CHECKPOINT_PAYLOAD_VERSION = 1
CHECKPOINT_SAVE_EVERY_N_EPOCHS = 0
CHECKPOINT_SAVE_EVERY_N_STEPS = 0
CHECKPOINT_SAVE_PRE_BLOCK = False
CHECKPOINT_SAVE_ON_BLOCK_END = True
CHECKPOINT_DATASET_DIRNAME = "datasets"
IN_MEMORY_CACHE = True


def _checkpoint_root(config, model, output_dir: str | None = None) -> Path:
    """Build a deterministic checkpoint root scoped to the calibration run shape.

    Namespacing by model id, dataset, and sample/sequence settings prevents
    accidental resume from an incompatible prior run.
    """
    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(getattr(config, "cache_dir", "./cache"))
    )
    model_tag = sanitize_checkpoint_component(str(getattr(model, "model_id", "model")))
    dataset_tag = sanitize_checkpoint_component(str(config.dataset_name))
    train_size = config.train_size
    val_size = config.val_size
    seqlen = config.training_seqlen
    run_tag = f"{model_tag}_{dataset_tag}_{train_size}_{val_size}_{seqlen}"
    return base_dir / CHECKPOINT_ROOT_DIRNAME / run_tag


def _to_cpu_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def _serialize_attention_metadata(
    attention_mask,
    position_ids,
    position_embeddings,
    position_embeddings_global,
    position_embeddings_local,
):
    # Attention/position metadata is required to replay layer forwards exactly
    # when resuming in the middle of block optimization.
    return {
        "attention_mask": _to_cpu_tensor(attention_mask),
        "position_ids": _to_cpu_tensor(position_ids),
        "position_embeddings": tuple(
            _to_cpu_tensor(t) if t is not None else None for t in position_embeddings
        )
        if position_embeddings is not None
        else None,
        "position_embeddings_global": _to_cpu_tensor(position_embeddings_global),
        "position_embeddings_local": _to_cpu_tensor(position_embeddings_local),
    }


def _restore_attention_metadata(state, device_obj: torch.device):
    # Rehydrate serialized attention metadata onto the active compute device.
    if not state:
        return None, None, None, None, None

    def _to_device(val):
        return val.to(device_obj) if isinstance(val, torch.Tensor) else val

    attention_mask = _to_device(state.get("attention_mask"))
    position_ids = _to_device(state.get("position_ids"))
    position_embeddings = state.get("position_embeddings")
    if position_embeddings is not None:
        position_embeddings = tuple(
            _to_device(t) if t is not None else None for t in position_embeddings
        )
    position_embeddings_global = _to_device(state.get("position_embeddings_global"))
    position_embeddings_local = _to_device(state.get("position_embeddings_local"))
    return (
        attention_mask,
        position_ids,
        position_embeddings,
        position_embeddings_global,
        position_embeddings_local,
    )


def _dump_dataset_to_disk(dataset: BlockTrainDataset, cache_path: str) -> None:
    os.makedirs(cache_path, exist_ok=True)
    data = dataset.data
    if isinstance(data, torch.Tensor):
        torch.save(data, os.path.join(cache_path, "dataset.pt"))


def _dataset_state_for_checkpoint(
    dataset: BlockTrainDataset, snapshot_root: Path, name: str
) -> dict[str, object]:
    # Serialize dataset pointers in a format that supports both:
    # 1) offloaded sharded cache paths, and
    # 2) in-memory tensors dumped as checkpoint-owned files.
    if dataset.off_load_to_disk and dataset.cache_path:
        cache_path = dataset.cache_path
        storage = "sharded"
        file_path = None
    else:
        cache_path = str(snapshot_root / name)
        _dump_dataset_to_disk(dataset, cache_path)
        storage = "single_file"
        file_path = str(Path(cache_path) / "dataset.pt")
    return {
        "size": dataset.size,
        "seqlen": dataset.seqlen,
        "hidden_size": dataset.hidden_size,
        "batch_size": dataset.batch_size,
        "dtype": dataset.dtype,
        "cache_path": cache_path,
        "active_batches": len(dataset),
        "storage": storage,
        "file_path": file_path,
    }


def _dataset_from_checkpoint(state: dict[str, object], fallback_dtype: torch.dtype):
    # Restore a `BlockTrainDataset` from either a single tensor file snapshot
    # or an existing on-disk sharded cache.
    dtype = _ensure_torch_dtype(state.get("dtype"), fallback=fallback_dtype)
    storage = state.get("storage")
    file_path = state.get("file_path")
    if storage == "single_file" and file_path:
        data = torch.load(file_path, map_location="cpu")
        dataset = BlockTrainDataset(
            int(state["size"]),
            int(state["seqlen"]),
            int(state["hidden_size"]),
            int(state["batch_size"]),
            dtype,
            cache_path=None,
            off_load_to_disk=False,
        )
        if isinstance(data, torch.Tensor):
            dataset.data = data.to(dtype)
            dataset._capacity_batches = data.shape[0]
            dataset._active_batches = data.shape[0]
    else:
        dataset = BlockTrainDataset(
            int(state["size"]),
            int(state["seqlen"]),
            int(state["hidden_size"]),
            int(state["batch_size"]),
            dtype,
            cache_path=str(state["cache_path"]),
            off_load_to_disk=True,
        )
    active_batches = state.get("active_batches")
    if isinstance(active_batches, int):
        dataset.set_active_batches(active_batches)
    return dataset


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device_obj: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device_obj)


def _build_cached_provider_state(
    provider: "CachedDatasetProvider", snapshot_root: Path, phase: str
) -> dict[str, object]:
    # Cached-provider checkpoints include dataset handles plus attention metadata,
    # so we can resume without recapturing hidden states for prior blocks.
    snapshot_root.mkdir(parents=True, exist_ok=True)
    datasets = {
        "fp_train": _dataset_state_for_checkpoint(
            provider.fp_train_inps, snapshot_root, "fp_train"
        ),
        "fp_val": _dataset_state_for_checkpoint(
            provider.fp_val_inps, snapshot_root, "fp_val"
        ),
        "quant_train": _dataset_state_for_checkpoint(
            provider.quant_train_inps, snapshot_root, "quant_train"
        ),
        "quant_val": _dataset_state_for_checkpoint(
            provider.quant_val_inps, snapshot_root, "quant_val"
        ),
    }
    attention_state = _serialize_attention_metadata(
        provider.attention_mask_batch,
        provider.position_ids_batch,
        provider.position_embeddings,
        provider.position_embeddings_global,
        provider.position_embeddings_local,
    )
    return {
        "mode": "cached",
        "phase": phase,
        "datasets": datasets,
        "attention": attention_state,
        "snapshot_root": str(snapshot_root),
    }


def _checkpoint_dataset_dir(
    checkpoint_root: Path, block_index: int, epoch: int, step: int, phase: str
) -> Path:
    # Deterministic naming keeps snapshot directories easy to map to checkpoint files.
    tag = f"block_{block_index}_epoch_{epoch}_step_{step}_{phase}"
    return checkpoint_root / CHECKPOINT_DATASET_DIRNAME / tag


def _prune_checkpoint_datasets(
    checkpoint_root: Path, snapshot_root: Path | None
) -> None:
    # Keep only the active snapshot directory to bound disk growth.
    # Safety checks ensure we only delete entries under the expected dataset root.
    if snapshot_root is None:
        return
    dataset_root = checkpoint_root / CHECKPOINT_DATASET_DIRNAME
    if not dataset_root.exists():
        return
    try:
        snapshot_root = snapshot_root.resolve()
    except OSError:
        return
    try:
        dataset_root_resolved = dataset_root.resolve()
    except OSError:
        return
    if dataset_root_resolved not in snapshot_root.parents and snapshot_root != dataset_root_resolved:
        return
    for child in dataset_root.iterdir():
        if child.resolve() == snapshot_root:
            continue
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink()
        except OSError:
            continue


def _apply_ring_buffer_provider_state(
    provider: "RingBufferProvider", state: dict, device_obj: torch.device
) -> None:
    # Ring-buffer mode does not persist full dataset tensors, but it still needs
    # attention metadata to continue from an in-block checkpoint.
    attention_state = state.get("attention")
    if attention_state:
        (
            provider.attention_mask_batch,
            provider.position_ids_batch,
            provider.position_embeddings,
            provider.position_embeddings_global,
            provider.position_embeddings_local,
        ) = _restore_attention_metadata(attention_state, device_obj)


def _collate_calibration_batch(samples, device, pad_token_id, target_seq_len=None):
    first = samples[0]
    if isinstance(first, torch.Tensor):
        batch = torch.cat(samples, dim=0)
        return batch.to(device)


    if any(isinstance(s, Mapping) and "labels" in s for s in samples):
        samples = [
            {k: v for k, v in s.items() if k != "labels"}
            if isinstance(s, Mapping)
            else s
            for s in samples
        ]

    seq_len = None
    if any("input_ids" in sample for sample in samples):
        if target_seq_len is not None:
            seq_len = int(target_seq_len)
        else:
            seq_len = max(
                sample["input_ids"].shape[-1]
                for sample in samples
                if "input_ids" in sample
            )

    collated: dict[str, torch.Tensor] = {}
    keys = set().union(*(sample.keys() for sample in samples))
    for key in keys:
        tensors = [sample[key] for sample in samples if key in sample]
        if not tensors:
            continue
        needs_pad = (
            seq_len is not None
            and key not in _NO_PAD_KEYS
            and any(
                tensor.ndim >= 1 and tensor.shape[-1] != seq_len for tensor in tensors
            )
        )
        if needs_pad and seq_len is not None:
            pad_value = 0
            if key in _DEFAULT_PAD_KEYS:
                pad_value = _DEFAULT_PAD_KEYS[key](pad_token_id)
            tensors = [
                torch.nn.functional.pad(
                    tensor,
                    (0, seq_len - tensor.shape[-1]),
                    value=pad_value,
                )
                if tensor.shape[-1] < seq_len
                else tensor[..., :seq_len]
                for tensor in tensors
            ]
        collated[key] = torch.cat(tensors, dim=0).to(device)
    return collated


def _ensure_torch_dtype(value, fallback=torch.float16):
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        attr = value.lower()
        if hasattr(torch, attr):
            candidate = torch.__dict__[attr]
        else:
            candidate = None
        if isinstance(candidate, torch.dtype):
            return candidate
    return fallback


def _autocast_context(device_obj: torch.device, target_dtype: torch.dtype | None):
    """Return an autocast context aligned to the requested target dtype."""
    if isinstance(target_dtype, torch.dtype) and target_dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        return torch.amp.autocast(device_type=device_obj.type, dtype=target_dtype)
    return nullcontext()


def _invoke_model_forward(model, batch_inputs):
    if isinstance(batch_inputs, torch.Tensor):
        return model(batch_inputs)
    if isinstance(batch_inputs, Mapping):
        return model(**batch_inputs)
    raise TypeError(f"Unsupported calibration batch type: {type(batch_inputs)}")


def _repeat_first_dim_if_needed(tensor, target_batch):
    if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
        return tensor
    if tensor.shape[0] == target_batch or target_batch <= 1:
        return tensor
    if tensor.shape[0] == 1:
        repeat_dims = [target_batch] + [1] * (tensor.ndim - 1)
        return tensor.repeat(*repeat_dims)
    return tensor


def _repeat_position_embeddings_tuple(position_embeddings, target_batch, device):
    if position_embeddings is None:
        return None
    repeated = []
    for tensor in position_embeddings:
        if tensor is None:
            repeated.append(None)
            continue
        rep = _repeat_first_dim_if_needed(tensor, target_batch)
        repeated.append(rep.to(device))
    return tuple(repeated)


def _layer_hidden_states(layer_output):
    """Return the hidden-states tensor from a decoder layer's output.

    Older decoder layers (Llama, Qwen2) return a tuple ``(hidden_states, ...)``;
    newer ones (e.g. Qwen3-VL) return the hidden-states tensor directly. Using
    ``output[0]`` blindly would slice off batch element 0 of a bare tensor,
    collapsing ``(B, S, H)`` to ``(S, H)`` -- discarding half the calibration
    batch and producing a broadcast-mismatched reconstruction loss.
    """
    if isinstance(layer_output, (tuple, list)):
        return layer_output[0]
    return layer_output


def update_dataset(
    layer,
    dataset,
    dev,
    attention_mask,
    position_ids,
    position_embeddings=None,
    position_embeddings_global=None,
    position_embeddings_local=None,
    autocast_dtype: torch.dtype | None = None,
):
    device_obj = torch.device(dev)
    with torch.no_grad():
        with _autocast_context(device_obj, autocast_dtype):
            for index, inps in enumerate(dataset):
                inps = inps.to(device_obj)
                if inps.ndim == 2:
                    inps = inps.unsqueeze(0)
                batch_size = inps.shape[0]
                seq_len = inps.shape[1]
                cache_position = torch.arange(seq_len, device=device_obj)
                attn_mask = _repeat_first_dim_if_needed(attention_mask, batch_size)
                if isinstance(attn_mask, torch.Tensor):
                    attn_mask = attn_mask.to(device_obj).float()
                pos_ids = _repeat_first_dim_if_needed(position_ids, batch_size)
                if isinstance(pos_ids, torch.Tensor):
                    pos_ids = pos_ids.to(device_obj)
                positional_embeddings = _repeat_position_embeddings_tuple(
                    position_embeddings, batch_size, device_obj
                )
                pos_emb_global = _repeat_first_dim_if_needed(
                    position_embeddings_global, batch_size
                )
                if isinstance(pos_emb_global, torch.Tensor):
                    pos_emb_global = pos_emb_global.to(device_obj)
                pos_emb_local = _repeat_first_dim_if_needed(
                    position_embeddings_local, batch_size
                )
                if isinstance(pos_emb_local, torch.Tensor):
                    pos_emb_local = pos_emb_local.to(device_obj)

                new_data = _layer_hidden_states(
                    layer(
                        inps,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        position_embeddings=positional_embeddings,
                        position_embeddings_global=pos_emb_global,
                        position_embeddings_local=pos_emb_local,
                        cache_position=cache_position,
                        use_cache=False,
                    )
                ).to("cpu")
                dataset.update_data(index, new_data)


class ForwardCatcher(nn.Module):
    """
    Wraps a layer to capture its outputs and attention/position metadata.
    Used to record activations without altering forward logic elsewhere.
    """

    def __init__(self, module, dataset):
        super().__init__()
        self.module = module
        self.dataset = dataset
        self.index = 0
        self.attention_mask = None
        self.position_ids = None
        self.position_embeddings = None
        self.position_embeddings_global = None
        self.position_embeddings_local = None

    def __getattr__(self, name):
        # Make the catcher a transparent stand-in for the wrapped layer:
        # delegate any attribute the wrapper does not define to the real
        # module.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("module"), name)

    def forward(self, hidden_states, **kwargs):
        self.dataset.update_data(self.index, hidden_states.squeeze(0).to("cpu"))
        self.index += 1
        if self.attention_mask is None:
            self.attention_mask = kwargs.get("attention_mask")
        if self.position_ids is None:
            self.position_ids = kwargs.get("position_ids")
        if self.position_embeddings is None:
            pe = kwargs.get("position_embeddings")
            if pe is not None:
                self.position_embeddings = tuple(
                    tensor.detach().cpu() if tensor is not None else None
                    for tensor in pe
                )
        if self.position_embeddings_global is None:
            self.position_embeddings_global = kwargs.get("position_embeddings_global")
        if self.position_embeddings_local is None:
            self.position_embeddings_local = kwargs.get("position_embeddings_local")
        raise ValueError


def _build_quant_layer(layer, block_index, wbits_config, config, device_obj):
    """Deepcopy a layer and replace Linear ops with QuantLinear using per-layer wbits."""
    qlayer = copy.deepcopy(layer)
    for name, module in qlayer.named_modules():
        if isinstance(module, nn.Linear):
            layer_prefix = wbits_config.get("layers_name_prefix", "")
            full_layer_name = (
                f"{layer_prefix}.{block_index}.{name}"
                if layer_prefix
                else f"{block_index}.{name}"
            )
            # wbits_config is a dict mapping layer names (e.g., "layers.3.self_attn.q_proj")
            # to bit-widths. The key must match the module name used by get_named_linears().
            wbits = wbits_config.get(full_layer_name, config.w_bits)
            quantlinear = QuantLinear(module, wbits, config.group_size)
            set_op_by_name(qlayer, name, quantlinear)
    qlayer.to(device_obj)
    return qlayer


def _rebuild_quantized_block(layer, block_index, wbits_config, config, device_obj):
    """
    Recreate the quantized module structure for a completed block so that
    checkpointed state dicts can be loaded reliably.
    """
    qlayer = _build_quant_layer(layer, block_index, wbits_config, config, device_obj)
    if config.real_quant:
        _maybe_convert_real_quant(qlayer, config)
    return qlayer


def _maybe_convert_real_quant(qlayer, config):
    """Convert fake quant modules to real quant representation if requested."""
    if not config.real_quant:
        return
    named_linears = get_named_linears(qlayer, QuantLinear)
    for name, module in named_linears.items():
        scales = module.weight_quantizer.scale.clamp(1e-4, 1e4).detach()
        zeros = module.weight_quantizer.zero_point.detach().to("cpu").round()
        group_size = module.weight_quantizer.group_size
        dim0 = module.weight.shape[0]
        scales = scales.view(dim0, -1).transpose(0, 1).contiguous()
        zeros = zeros.view(dim0, -1).transpose(0, 1).contiguous()
        if hasattr(module.weight_quantizer, "n_bits"):
            bit_width = module.weight_quantizer.n_bits
        else:
            bit_width = config.w_bits
        q_linear = int_linear_real.QuantLinear(
            bit_width,
            group_size,
            module.in_features,
            module.out_features,
            module.bias is not None,
        )
        q_linear.pack(module.cpu(), scales.float().cpu(), zeros.float().cpu())
        set_op_by_name(qlayer, name, q_linear)


def _build_optim_and_schedulers(qlayer, total_training_iteration, config, device_obj):
    """Prepare optimizer, schedulers, and parameter group indices for quant + weight finetuning."""
    param = []
    quant_scheduler = None
    weight_scheduler = None
    quant_index = None
    weight_index = None
    param_group_index = 0

    if config.quant_lr > 0:
        set_quant_parameters(qlayer, True)
        param.append({"params": list(quant_parameters(qlayer)), "lr": config.quant_lr})
        dummy_opt = torch.optim.AdamW(
            [torch.tensor(0.0, device=device_obj)], lr=config.quant_lr
        )
        quant_scheduler = CosineAnnealingLR(
            dummy_opt,
            T_max=total_training_iteration,
            eta_min=config.quant_lr / config.min_lr_factor,
        )
        quant_index = param_group_index
        param_group_index += 1
    else:
        set_quant_parameters(qlayer, False)

    if config.weight_lr > 0:
        set_weight_parameters(qlayer, True)
        param.append(
            {"params": list(weight_parameters(qlayer)), "lr": config.weight_lr}
        )
        dummy_opt = torch.optim.AdamW(
            [torch.tensor(0.0, device=device_obj)], lr=config.weight_lr
        )
        weight_scheduler = CosineAnnealingLR(
            dummy_opt,
            T_max=total_training_iteration,
            eta_min=config.weight_lr / config.min_lr_factor,
        )
        weight_index = param_group_index
        param_group_index += 1
    else:
        set_weight_parameters(qlayer, False)

    optimizer = torch.optim.AdamW(param, weight_decay=config.wd)
    return optimizer, quant_scheduler, weight_scheduler, quant_index, weight_index


class CachedDatasetProvider:
    """
    Handles cached (full) dataset capture and reuse across blocks.
    """

    def __init__(
        self,
        model,
        config,
        pad_token_id,
        trainloader,
        valloader,
        device_obj,
        dtype,
        resume_state: dict | None = None,
    ):
        self.model = model
        self.layers = model.layers
        self.config = config
        self.pad_token_id = pad_token_id
        self.trainloader = trainloader
        self.valloader = valloader
        self.device_obj = device_obj
        self.dtype = dtype

        self.fp_train_cache_path = None
        self.fp_val_cache_path = None
        self.quant_train_cache_path = None
        self.quant_val_cache_path = None
        self._resumed = False
        if resume_state is not None:
            # Resume path skips initial capture and rebuilds datasets from checkpoint.
            self._restore_from_state(resume_state)
            self._resumed = True
            return
        self._setup_cache_paths()

        self.fp_train_inps = BlockTrainDataset(
            config.train_size,
            config.training_seqlen,
            model.get_hidden_size(),
            config.batch_size,
            dtype,
            cache_path=self.fp_train_cache_path,
            off_load_to_disk=config.off_load_to_disk,
        )
        self.fp_val_inps = BlockTrainDataset(
            config.val_size,
            config.training_seqlen,
            model.get_hidden_size(),
            config.batch_size,
            dtype,
            cache_path=self.fp_val_cache_path,
            off_load_to_disk=config.off_load_to_disk,
        )

        self.attention_mask_batch = None
        self.position_ids_batch = None
        self.position_embeddings = None
        self.position_embeddings_global = None
        self.position_embeddings_local = None

        self._capture_initial_hidden_states()
        self._prepare_quant_datasets()

    def _restore_from_state(self, resume_state: dict) -> None:
        # Expect all four cached dataset partitions. Partial data would produce
        # inconsistent train/val behavior, so fail early here.
        datasets = resume_state.get("datasets") or {}
        fp_train_state = datasets.get("fp_train")
        fp_val_state = datasets.get("fp_val")
        quant_train_state = datasets.get("quant_train")
        quant_val_state = datasets.get("quant_val")
        if not (fp_train_state and fp_val_state and quant_train_state and quant_val_state):
            raise ValueError("Checkpoint is missing cached dataset state.")

        self.fp_train_cache_path = fp_train_state.get("cache_path")
        self.fp_val_cache_path = fp_val_state.get("cache_path")
        self.quant_train_cache_path = quant_train_state.get("cache_path")
        self.quant_val_cache_path = quant_val_state.get("cache_path")

        self.fp_train_inps = _dataset_from_checkpoint(fp_train_state, self.dtype)
        self.fp_val_inps = _dataset_from_checkpoint(fp_val_state, self.dtype)
        self.quant_train_inps = _dataset_from_checkpoint(quant_train_state, self.dtype)
        self.quant_val_inps = _dataset_from_checkpoint(quant_val_state, self.dtype)

        # Restore attention metadata exactly as captured at save time.
        (
            self.attention_mask_batch,
            self.position_ids_batch,
            self.position_embeddings,
            self.position_embeddings_global,
            self.position_embeddings_local,
        ) = _restore_attention_metadata(
            resume_state.get("attention") or {}, self.device_obj
        )

    def _setup_cache_paths(self):
        if not self.config.off_load_to_disk:
            return
        flag = time.time()
        self.fp_train_cache_path = (
            f"{self.config.cache_dir}/{flag}/block_training_fp_train"
        )
        self.fp_val_cache_path = f"{self.config.cache_dir}/{flag}/block_training_fp_val"
        self.quant_train_cache_path = (
            f"{self.config.cache_dir}/{flag}/block_training_quant_train"
        )
        self.quant_val_cache_path = (
            f"{self.config.cache_dir}/{flag}/block_training_quant_val"
        )
        for path in [
            self.fp_train_cache_path,
            self.fp_val_cache_path,
            self.quant_train_cache_path,
            self.quant_val_cache_path,
        ]:
            if os.path.exists(path):
                shutil.rmtree(path)

    def _capture_initial_hidden_states(self):
        layers = self.layers
        layers[0] = ForwardCatcher(layers[0], self.fp_train_inps)
        iters = len(self.trainloader) // self.config.batch_size
        with torch.no_grad():
            for i in range(iters):
                samples = [
                    self.trainloader[j][0]
                    for j in range(
                        i * self.config.batch_size, (i + 1) * self.config.batch_size
                    )
                ]
                data = _collate_calibration_batch(
                    samples,
                    self.device_obj,
                    self.pad_token_id,
                    target_seq_len=(
                        self.config.training_seqlen
                        if self.model.is_multimodal
                        else None
                    ),
                )
                try:
                    _invoke_model_forward(self.model.model, data)
                except ValueError:
                    pass
        layers[0] = layers[0].module

        layers[0] = ForwardCatcher(layers[0], self.fp_val_inps)
        iters = len(self.valloader) // self.config.batch_size
        with torch.no_grad():
            for i in range(iters):
                samples = [
                    self.valloader[j][0]
                    for j in range(
                        i * self.config.batch_size, (i + 1) * self.config.batch_size
                    )
                ]
                data = _collate_calibration_batch(
                    samples,
                    self.device_obj,
                    self.pad_token_id,
                    target_seq_len=(
                        self.config.training_seqlen
                        if self.model.is_multimodal
                        else None
                    ),
                )
                try:
                    _invoke_model_forward(self.model.model, data)
                except ValueError:
                    pass
        attention_mask = layers[0].attention_mask
        position_ids = layers[0].position_ids
        position_embeddings = (
            layers[0].position_embeddings
            if hasattr(layers[0], "position_embeddings")
            else None
        )
        position_embeddings_global = (
            layers[0].position_embeddings_global
            if hasattr(layers[0], "position_embeddings_global")
            else None
        )
        position_embeddings_local = (
            layers[0].position_embeddings_local
            if hasattr(layers[0], "position_embeddings_local")
            else None
        )
        layers[0] = layers[0].module

        if attention_mask is not None:
            self.attention_mask_batch = _repeat_first_dim_if_needed(
                attention_mask, self.config.batch_size
            ).float()
        else:
            logger.info(
                "No attention mask caught from the first layer. Seems that model's attention works without a mask."
            )
            self.attention_mask_batch = None

        self.position_ids_batch = _repeat_first_dim_if_needed(
            position_ids, self.config.batch_size
        )
        self.position_embeddings = _repeat_position_embeddings_tuple(
            position_embeddings, self.config.batch_size, self.device_obj
        )
        self.position_embeddings_global = _repeat_first_dim_if_needed(
            position_embeddings_global, self.config.batch_size
        )
        if isinstance(self.position_embeddings_global, torch.Tensor):
            self.position_embeddings_global = self.position_embeddings_global.to(
                self.device_obj
            )
        self.position_embeddings_local = _repeat_first_dim_if_needed(
            position_embeddings_local, self.config.batch_size
        )
        if isinstance(self.position_embeddings_local, torch.Tensor):
            self.position_embeddings_local = self.position_embeddings_local.to(
                self.device_obj
            )

        layers[0] = layers[0].cpu()
        self.model.embedding = self.model.embedding.cpu()
        self.model.model_norm = self.model.model_norm.cpu()
        if hasattr(self.model, "rope"):
            self.model.rope = self.model.rope.cpu()
        if self.device_obj.type == "cuda":
            torch.cuda.empty_cache()

    def _prepare_quant_datasets(self):
        if self.config.off_load_to_disk:
            shutil.copytree(self.fp_train_cache_path, self.quant_train_cache_path)
            shutil.copytree(self.fp_val_cache_path, self.quant_val_cache_path)
            self.quant_train_inps = BlockTrainDataset(
                self.config.train_size,
                self.config.training_seqlen,
                self.model.get_hidden_size(),
                self.config.batch_size,
                self.dtype,
                cache_path=self.quant_train_cache_path,
                off_load_to_disk=self.config.off_load_to_disk,
            )
            self.quant_val_inps = BlockTrainDataset(
                self.config.val_size,
                self.config.training_seqlen,
                self.model.get_hidden_size(),
                self.config.batch_size,
                self.dtype,
                cache_path=self.quant_val_cache_path,
                off_load_to_disk=self.config.off_load_to_disk,
            )
        else:
            self.quant_train_inps = BlockTrainDataset(
                self.config.train_size,
                self.config.training_seqlen,
                self.model.get_hidden_size(),
                self.config.batch_size,
                self.dtype,
                cache_path=None,
                off_load_to_disk=False,
            )
            self.quant_val_inps = BlockTrainDataset(
                self.config.val_size,
                self.config.training_seqlen,
                self.model.get_hidden_size(),
                self.config.batch_size,
                self.dtype,
                cache_path=None,
                off_load_to_disk=False,
            )
            for index, data in enumerate(self.fp_train_inps):
                self.quant_train_inps.update_data(index, data)
            for index, data in enumerate(self.fp_val_inps):
                self.quant_val_inps.update_data(index, data)

    @property
    def num_train_batches(self) -> int:
        return len(self.fp_train_inps)

    @property
    def num_val_batches(self) -> int:
        return len(self.fp_val_inps)

    @property
    def attention_metadata(self):
        return (
            self.attention_mask_batch,
            self.position_ids_batch,
            self.position_embeddings,
            self.position_embeddings_global,
            self.position_embeddings_local,
        )

    def prepare_block(self, qlayer, block_index, teacher_layer=None):
        if self.config.epochs > 0:
            set_quant_state(qlayer, weight_quant=False)
            update_dataset(
                qlayer,
                self.fp_train_inps,
                self.device_obj,
                self.attention_mask_batch,
                self.position_ids_batch,
                position_embeddings=self.position_embeddings,
                position_embeddings_global=self.position_embeddings_global,
                position_embeddings_local=self.position_embeddings_local,
                autocast_dtype=self.dtype,
            )
            update_dataset(
                qlayer,
                self.fp_val_inps,
                self.device_obj,
                self.attention_mask_batch,
                self.position_ids_batch,
                position_embeddings=self.position_embeddings,
                position_embeddings_global=self.position_embeddings_global,
                position_embeddings_local=self.position_embeddings_local,
                autocast_dtype=self.dtype,
            )

    def iter_train_pairs(self, block_index, teacher_layer=None):
        # Each rank iterates over its own shard of calibration batches.
        world_size = get_world_size()
        rank = get_rank()
        total_batches = len(self.quant_train_inps)
        start, end = _shard_indices(total_batches, world_size, rank)
        for idx in range(start, end):
            yield self.quant_train_inps[idx], self.fp_train_inps[idx]

    def iter_val_pairs(self, block_index, teacher_layer=None):
        if self.num_val_batches == 0:
            return tuple()
        return zip(self.quant_val_inps, self.fp_val_inps)

    @property
    def local_num_train_batches(self) -> int:
        # Local shard size drives per-rank epoch length in multi-GPU training.
        start, end = _shard_indices(
            len(self.quant_train_inps), get_world_size(), get_rank()
        )
        return max(0, end - start)

    def post_block(self, qlayer, block_index):
        if self.config.epochs > 0:
            update_dataset(
                qlayer,
                self.quant_train_inps,
                self.device_obj,
                self.attention_mask_batch,
                self.position_ids_batch,
                position_embeddings=self.position_embeddings,
                position_embeddings_global=self.position_embeddings_global,
                position_embeddings_local=self.position_embeddings_local,
            )
            update_dataset(
                qlayer,
                self.quant_val_inps,
                self.device_obj,
                self.attention_mask_batch,
                self.position_ids_batch,
                position_embeddings=self.position_embeddings,
                position_embeddings_global=self.position_embeddings_global,
                position_embeddings_local=self.position_embeddings_local,
            )

    def cleanup(self):
        if not self.config.off_load_to_disk:
            return
        for path in [
            self.fp_train_cache_path,
            self.fp_val_cache_path,
            self.quant_train_cache_path,
            self.quant_val_cache_path,
        ]:
            if path and os.path.exists(path):
                shutil.rmtree(path)


class RingBufferProvider:
    """
    Streams calibration batches through a ring buffer to honor train_size_in_memory.
    """

    def __init__(
        self,
        model,
        config,
        pad_token_id,
        trainloader,
        valloader,
        device_obj,
        dtype,
    ):
        self.model = model
        self.layers = model.layers
        self.config = config
        self.pad_token_id = pad_token_id
        self.trainloader = trainloader
        self.valloader = valloader
        self.device_obj = device_obj
        self.dtype = dtype

        self.batch_size = config.batch_size
        self.total_train_samples = len(trainloader)
        if self.total_train_samples == 0:
            raise ValueError("Training loader is empty; cannot run ring-buffer QAT.")
        if self.total_train_samples % self.batch_size != 0:
            raise ValueError(
                "train_size must be divisible by batch_size for ring-buffer QAT."
            )

        train_mem_limit = config.train_size_in_memory
        if train_mem_limit is None:
            train_mem_limit = config.train_size
        self.chunk_sample_limit = min(
            config.train_size, max(self.batch_size, train_mem_limit)
        )
        if self.chunk_sample_limit % self.batch_size != 0:
            raise ValueError("train_size_in_memory must be divisible by batch_size.")

        self.total_train_batches = self.total_train_samples // self.batch_size
        self.chunk_batch_capacity = self.chunk_sample_limit // self.batch_size
        self.total_chunks = math.ceil(
            self.total_train_batches / self.chunk_batch_capacity
        )
        logger.info(
            "Processing %d calibration batches via ring buffer (%d samples per chunk).",
            self.total_train_batches,
            self.chunk_sample_limit,
        )

        self.fp_chunk_inps = BlockTrainDataset(
            self.chunk_sample_limit,
            config.training_seqlen,
            model.get_hidden_size(),
            self.batch_size,
            dtype,
            cache_path=None,
            off_load_to_disk=False,
        )
        self.quant_chunk_inps = BlockTrainDataset(
            self.chunk_sample_limit,
            config.training_seqlen,
            model.get_hidden_size(),
            self.batch_size,
            dtype,
            cache_path=None,
            off_load_to_disk=False,
        )

        val_total_samples = len(self.valloader)
        self.val_batches = val_total_samples // self.batch_size
        self.usable_val_samples = self.val_batches * self.batch_size

        self.fp_val_inps = None
        self.quant_val_inps = None

        self.attention_mask_batch = None
        self.position_ids_batch = None
        self.position_embeddings = None
        self.position_embeddings_global = None
        self.position_embeddings_local = None

    @property
    def num_train_batches(self) -> int:
        return self.total_train_batches

    @property
    def num_val_batches(self) -> int:
        return self.val_batches

    @property
    def attention_metadata(self):
        return (
            self.attention_mask_batch,
            self.position_ids_batch,
            self.position_embeddings,
            self.position_embeddings_global,
            self.position_embeddings_local,
        )

    def _module_on_device(self, module) -> bool:
        try:
            param = next(module.parameters())
            return param.device == self.device_obj
        except StopIteration:
            try:
                buf = next(module.buffers())
                return buf.device == self.device_obj
            except StopIteration:
                return False

    def _move_prefix_to_device(
        self, upto_index: int
    ) -> tuple[list[int], bool, bool, bool]:
        moved_indices: list[int] = []
        embedding_moved = False
        norm_moved = False
        rope_moved = False
        # model here is the internal wrapper (with .embedding/.model_norm), not a raw HF model.
        if hasattr(self.model, "embedding") and not self._module_on_device(
            self.model.embedding
        ):
            self.model.embedding = self.model.embedding.to(
                device=self.device_obj, dtype=self.dtype
            )
            embedding_moved = True
        if hasattr(self.model, "model_norm") and not self._module_on_device(
            self.model.model_norm
        ):
            self.model.model_norm = self.model.model_norm.to(
                device=self.device_obj, dtype=self.dtype
            )
            norm_moved = True
        if hasattr(self.model, "rope"):
            rope_obj = self.model.rope
            rope_device = rope_obj.device if hasattr(rope_obj, "device") else None
            if hasattr(rope_obj, "to") and rope_device != self.device_obj:
                self.model.rope = rope_obj.to(self.device_obj)
                rope_moved = True
        for idx in range(upto_index):
            module = self.layers[idx]
            if not self._module_on_device(module):
                self.layers[idx] = module.to(device=self.device_obj, dtype=self.dtype)
                moved_indices.append(idx)
        return moved_indices, embedding_moved, norm_moved, rope_moved

    def _restore_prefix(self, moved_indices, embedding_moved, norm_moved, rope_moved):
        for idx in moved_indices:
            self.layers[idx] = self.layers[idx].to("cpu")
        if embedding_moved:
            self.model.embedding = self.model.embedding.to("cpu")
        if norm_moved:
            self.model.model_norm = self.model.model_norm.to("cpu")
        if rope_moved and hasattr(self.model, "rope"):
            self.model.rope = self.model.rope.to("cpu")

    def _capture_batches(
        self,
        block_index,
        dataset,
        data_source,
        batch_start,
        num_batches,
    ):
        dataset.set_active_batches(num_batches)
        moved_prefix, embedding_moved, norm_moved, rope_moved = (
            self._move_prefix_to_device(block_index)
        )
        layer_module = self.layers[block_index]
        if not self._module_on_device(layer_module):
            layer_module = layer_module.to(device=self.device_obj, dtype=self.dtype)
            self.layers[block_index] = layer_module
        catcher = ForwardCatcher(layer_module, dataset)
        self.layers[block_index] = catcher
        try:
            with torch.no_grad():
                for local_batch in range(num_batches):
                    sample_start = (batch_start + local_batch) * self.batch_size
                    samples = [
                        data_source[sample_start + offset][0]
                        for offset in range(self.batch_size)
                    ]
                    data = _collate_calibration_batch(
                        samples,
                        self.device_obj,
                        self.pad_token_id,
                        target_seq_len=(
                            self.config.training_seqlen
                            if self.model.is_multimodal
                            else None
                        ),
                    )
                    try:
                        _invoke_model_forward(self.model.model, data)
                    except ValueError:
                        pass
        finally:
            restored = catcher.module
            self.layers[block_index] = restored
            self._restore_prefix(moved_prefix, embedding_moved, norm_moved, rope_moved)
        return catcher

    def _maybe_set_attention_metadata(self, catcher):
        if self.attention_mask_batch is None:
            attn = catcher.attention_mask
            if attn is not None:
                self.attention_mask_batch = _repeat_first_dim_if_needed(
                    attn, self.batch_size
                ).float()
            else:
                self.attention_mask_batch = None
        if self.position_ids_batch is None:
            pos_ids = catcher.position_ids
            if pos_ids is not None:
                self.position_ids_batch = _repeat_first_dim_if_needed(
                    pos_ids, self.batch_size
                )
        if self.position_embeddings is None:
            self.position_embeddings = _repeat_position_embeddings_tuple(
                catcher.position_embeddings, self.batch_size, self.device_obj
            )
        if self.position_embeddings_global is None:
            global_pe = catcher.position_embeddings_global
            self.position_embeddings_global = _repeat_first_dim_if_needed(
                global_pe, self.batch_size
            )
            if isinstance(self.position_embeddings_global, torch.Tensor):
                self.position_embeddings_global = self.position_embeddings_global.to(
                    self.device_obj
                )
        if self.position_embeddings_local is None:
            local_pe = catcher.position_embeddings_local
            self.position_embeddings_local = _repeat_first_dim_if_needed(
                local_pe, self.batch_size
            )
            if isinstance(self.position_embeddings_local, torch.Tensor):
                self.position_embeddings_local = self.position_embeddings_local.to(
                    self.device_obj
                )

    def _copy_dataset(self, src, dst):
        dst.set_active_batches(len(src))
        for idx in range(len(src)):
            dst.update_data(idx, src[idx])

    def _ensure_val_data(self, block_index, teacher_layer):
        if self.usable_val_samples <= 0 or self.fp_val_inps is not None:
            return
        self.fp_val_inps = BlockTrainDataset(
            self.usable_val_samples,
            self.config.training_seqlen,
            self.model.get_hidden_size(),
            self.batch_size,
            self.dtype,
            cache_path=None,
            off_load_to_disk=False,
        )
        self.quant_val_inps = BlockTrainDataset(
            self.usable_val_samples,
            self.config.training_seqlen,
            self.model.get_hidden_size(),
            self.batch_size,
            self.dtype,
            cache_path=None,
            off_load_to_disk=False,
        )
        catcher = self._capture_batches(
            block_index,
            self.fp_val_inps,
            self.valloader,
            batch_start=0,
            num_batches=self.val_batches,
        )
        self._maybe_set_attention_metadata(catcher)
        self._copy_dataset(self.fp_val_inps, self.quant_val_inps)
        update_dataset(
            teacher_layer,
            self.fp_val_inps,
            self.device_obj,
            self.attention_mask_batch,
            self.position_ids_batch,
            position_embeddings=self.position_embeddings,
            position_embeddings_global=self.position_embeddings_global,
            position_embeddings_local=self.position_embeddings_local,
            autocast_dtype=self.dtype,
        )

    def prepare_block(self, qlayer, block_index, teacher_layer):
        self._ensure_val_data(block_index, teacher_layer)

    def iter_train_pairs(self, block_index, teacher_layer):
        batch_start = 0
        while batch_start < self.total_train_batches:
            chunk_batches = min(
                self.chunk_batch_capacity, self.total_train_batches - batch_start
            )
            catcher = self._capture_batches(
                block_index,
                self.fp_chunk_inps,
                self.trainloader,
                batch_start=batch_start,
                num_batches=chunk_batches,
            )
            self._maybe_set_attention_metadata(catcher)
            self._copy_dataset(self.fp_chunk_inps, self.quant_chunk_inps)
            update_dataset(
                teacher_layer,
                self.fp_chunk_inps,
                self.device_obj,
                self.attention_mask_batch,
                self.position_ids_batch,
                position_embeddings=self.position_embeddings,
                position_embeddings_global=self.position_embeddings_global,
                position_embeddings_local=self.position_embeddings_local,
                autocast_dtype=self.dtype,
            )
            world_size = get_world_size()
            rank = get_rank()
            # Shard the current chunk so each rank processes a disjoint slice.
            shard_start, shard_end = _shard_indices(chunk_batches, world_size, rank)
            if shard_start == shard_end:
                batch_start += chunk_batches
                continue
            for batch_idx, (quant_inps, fp_inps) in enumerate(
                zip(self.quant_chunk_inps, self.fp_chunk_inps)
            ):
                if batch_idx < shard_start:
                    continue
                if batch_idx >= shard_end:
                    break
                yield quant_inps, fp_inps
            batch_start += chunk_batches

    def iter_val_pairs(self, block_index, teacher_layer):
        if self.fp_val_inps is None or self.quant_val_inps is None:
            return tuple()
        return zip(self.quant_val_inps, self.fp_val_inps)

    def post_block(self, qlayer, block_index):
        return

    def cleanup(self):
        return

    @property
    def local_num_train_batches(self) -> int:
        # Report local shard size so schedulers are rank-consistent.
        start, end = _shard_indices(
            self.total_train_batches, get_world_size(), get_rank()
        )
        return max(0, end - start)


@dataclass
class BlockAPConfigRuntime:
    """Runtime-validated config view for Block-AP.

    This isolates Block-AP from implicit `getattr` checks against heterogeneous config
    objects and makes required fields explicit.
    """

    cache_dir: str
    dataset_name: str
    train_size: int
    val_size: int
    training_seqlen: int
    batch_size: int
    epochs: int
    quant_lr: float
    weight_lr: float
    min_lr_factor: int
    wd: float
    clip_grad: float
    early_stop: int
    off_load_to_disk: bool
    target_dtype: Any
    real_quant: bool
    w_bits: int
    group_size: int
    train_size_in_memory: int | None

    @classmethod
    def from_config(cls, config) -> "BlockAPConfigRuntime":
        required = (
            "cache_dir",
            "dataset_name",
            "train_size",
            "val_size",
            "training_seqlen",
            "batch_size",
            "epochs",
            "quant_lr",
            "weight_lr",
            "min_lr_factor",
            "wd",
            "clip_grad",
            "early_stop",
            "off_load_to_disk",
            "target_dtype",
            "real_quant",
            "w_bits",
            "group_size",
        )
        missing = [name for name in required if not hasattr(config, name)]
        if missing:
            missing_fields = ", ".join(sorted(missing))
            raise AttributeError(
                f"Block-AP config is missing required fields: {missing_fields}"
            )
        return cls(
            cache_dir=str(config.cache_dir),
            dataset_name=str(config.dataset_name),
            train_size=int(config.train_size),
            val_size=int(config.val_size),
            training_seqlen=int(config.training_seqlen),
            batch_size=int(config.batch_size),
            epochs=int(config.epochs),
            quant_lr=float(config.quant_lr),
            weight_lr=float(config.weight_lr),
            min_lr_factor=int(config.min_lr_factor),
            wd=float(config.wd),
            clip_grad=float(config.clip_grad),
            early_stop=int(config.early_stop),
            off_load_to_disk=bool(config.off_load_to_disk),
            target_dtype=config.target_dtype,
            real_quant=bool(config.real_quant),
            w_bits=int(config.w_bits),
            group_size=int(config.group_size),
            train_size_in_memory=getattr(config, "train_size_in_memory", None),
        )


@dataclass
class BlockAPResumeState:
    """Structured resume payload used by block-level training and checkpoint restore."""

    state: dict[str, Any]
    start_block_index: int
    epoch: int
    step: int
    in_block: bool
    best_val_loss: float | None
    early_stop_flag: int
    provider_state: dict[str, Any] | None
    model_state: Any
    qlayer_state: Any
    qlayer_training: bool | None
    teacher_state: Any
    optimizer_state: Any
    quant_scheduler_state: Any
    weight_scheduler_state: Any
    scaler_state: Any
    rng_state: dict[str, Any] | None

    def normalize_step_for_local_batches(self, local_train_batches: int) -> None:
        if (
            not self.in_block
            or local_train_batches <= 0
            or self.step < local_train_batches
        ):
            return
        extra_epochs = self.step // local_train_batches
        self.epoch += extra_epochs
        self.step = self.step % local_train_batches


def _ring_buffer_provider_state(provider: "RingBufferProvider") -> dict[str, Any]:
    return {
        "mode": "ring_buffer",
        "attention": _serialize_attention_metadata(
            provider.attention_mask_batch,
            provider.position_ids_batch,
            provider.position_embeddings,
            provider.position_embeddings_global,
            provider.position_embeddings_local,
        ),
    }


def _provider_state_for_checkpoint(provider, use_ring_buffer: bool):
    """Return provider-specific state for checkpoint payloads.

    Ring-buffer mode only needs attention metadata, while cached-mode dataset
    snapshots are constructed inside `_save_block_ap_checkpoint`.
    """
    if use_ring_buffer:
        return _ring_buffer_provider_state(provider)
    return None


def _load_valid_resume_state(
    *,
    checkpoint_manager: CheckpointManager,
    use_ring_buffer: bool,
    wbits_config,
    model,
) -> BlockAPResumeState | None:
    """Load and validate latest checkpoint payload for Block-AP resume."""

    # `payload` is the full checkpoint record as saved by `_save_block_ap_checkpoint`.
    # If no file exists, there is nothing to resume and the run starts from scratch.
    payload = checkpoint_manager.load_latest_checkpoint(CHECKPOINT_STAGE)
    if not payload:
        return None

    # The resume policy is intentionally fail-closed: any incompatibility below
    # returns None so the run restarts safely rather than partially replaying
    # with mismatched state.
    state = payload.get("state") or {}
    version = payload.get("version", CHECKPOINT_PAYLOAD_VERSION)
    if version != CHECKPOINT_PAYLOAD_VERSION:
        logger.warning("Checkpoint version mismatch; ignoring stored checkpoint.")
        return None
    if state.get("use_ring_buffer") != use_ring_buffer:
        logger.warning(
            "Checkpoint ring-buffer setting mismatch; ignoring stored checkpoint."
        )
        return None
    if state.get("world_size") != get_world_size():
        logger.warning(
            "Checkpoint world_size mismatch (saved=%s, current=%s); ignoring.",
            state.get("world_size"),
            get_world_size(),
        )
        return None
    if state.get("wbits_config") != wbits_config:
        logger.warning("Checkpoint wbits_config mismatch; ignoring stored checkpoint.")
        return None
    if state.get("model_id") not in (None, getattr(model, "model_id", None)):
        logger.warning(
            "Checkpoint model_id mismatch (saved=%s); ignoring stored checkpoint.",
            state.get("model_id"),
        )
        return None
    if payload.get("model_state") is None:
        logger.warning("Checkpoint missing model state; ignoring stored checkpoint.")
        return None

    # Provider compatibility guarantees that cached tensors / attention metadata
    # are interpreted by the same provider implementation used when checkpointed.
    provider_state = payload.get("provider_state") or {}
    if not use_ring_buffer and not provider_state:
        logger.warning(
            "Checkpoint missing cached provider state; ignoring stored checkpoint."
        )
        return None

    provider_mode = provider_state.get("mode")
    if use_ring_buffer and provider_mode not in (None, "ring_buffer"):
        logger.warning("Checkpoint provider mode mismatch for ring-buffer run; ignoring.")
        return None
    if not use_ring_buffer and provider_mode not in (None, "cached"):
        logger.warning("Checkpoint provider mode mismatch for cached run; ignoring.")
        return None

    if (
        state.get("in_block")
        and not use_ring_buffer
        and provider_state.get("phase") not in (None, "pre")
    ):
        logger.warning(
            "Checkpoint cached provider phase mismatch for in-block resume; ignoring."
        )
        return None
    if state.get("in_block") and payload.get("qlayer_state") is None:
        logger.warning(
            "Checkpoint missing in-block qlayer state; ignoring stored checkpoint."
        )
        return None
    if state.get("in_block") and use_ring_buffer and payload.get("teacher_state") is None:
        logger.warning(
            "Checkpoint missing ring-buffer teacher state; ignoring stored checkpoint."
        )
        return None

    if state.get("in_block"):
        # In-block resume needs optimizer/scaler snapshots when training had already
        # advanced; otherwise learning-rate state and AMP scaling would diverge.
        epoch_val = int(state.get("epoch", 0))
        step_val = int(state.get("step", 0))
        if (epoch_val > 0 or step_val > 0) and payload.get("optimizer_state") is None:
            logger.warning(
                "Checkpoint missing optimizer state for in-progress block; ignoring."
            )
            return None
        if (epoch_val > 0 or step_val > 0) and payload.get("loss_scaler_state") is None:
            logger.warning(
                "Checkpoint missing scaler state for in-progress block; ignoring."
            )
            return None

    return BlockAPResumeState(
        state=state,
        start_block_index=int(state.get("block_index", 0)),
        epoch=int(state.get("epoch", 0)),
        step=int(state.get("step", 0)),
        in_block=bool(state.get("in_block", False)),
        best_val_loss=(
            float(state.get("best_val_loss"))
            if state.get("best_val_loss") is not None
            else None
        ),
        early_stop_flag=int(state.get("early_stop_flag", 0)),
        provider_state=payload.get("provider_state"),
        model_state=payload.get("model_state"),
        qlayer_state=payload.get("qlayer_state"),
        qlayer_training=payload.get("qlayer_training"),
        teacher_state=payload.get("teacher_state"),
        optimizer_state=payload.get("optimizer_state"),
        quant_scheduler_state=payload.get("quant_scheduler_state"),
        weight_scheduler_state=payload.get("weight_scheduler_state"),
        scaler_state=payload.get("loss_scaler_state"),
        rng_state=payload.get("rng_state"),
    )


def _restore_model_from_resume_state(
    *,
    resume_state: BlockAPResumeState | None,
    model,
    layers,
    wbits_config,
    config: BlockAPConfigRuntime,
    device_obj: torch.device,
) -> None:
    """Restore model weights and RNG from a validated resume payload."""

    if resume_state is None or resume_state.model_state is None:
        return
    cpu_device = torch.device("cpu")
    for idx in range(min(resume_state.start_block_index, len(layers))):
        restored = _rebuild_quantized_block(
            layers[idx], idx, wbits_config, config, cpu_device
        )
        layers[idx] = restored.to("cpu")
    missing, unexpected = model.model.load_state_dict(
        resume_state.model_state, strict=False
    )
    if missing or unexpected:
        logger.warning(
            "Checkpoint load reported missing=%d unexpected=%d keys.",
            len(missing),
            len(unexpected),
        )
    set_quant_state(model.model, weight_quant=False)
    restore_rng_state(resume_state.rng_state, device_obj, warning_prefix="block_ap")


def _save_block_ap_checkpoint(
    *,
    checkpoint_manager: CheckpointManager | None,
    checkpoint_root: Path | None,
    provider,
    use_ring_buffer: bool,
    model,
    wbits_config,
    device_obj: torch.device,
    block_index: int,
    epoch: int,
    step: int,
    in_block: bool,
    qlayer_core=None,
    teacher_layer=None,
    optimizer=None,
    quant_scheduler=None,
    weight_scheduler=None,
    loss_scaler=None,
    provider_state: dict[str, Any] | None = None,
    provider_phase: str | None = None,
    best_val_loss: float | None = None,
    early_stop_flag: int = 0,
    status: StageStatus | None = None,
) -> None:
    """Persist Block-AP checkpoint payload with optional provider snapshots."""

    # Fast no-op on disabled checkpointing keeps hot training loops cheap.
    if checkpoint_manager is None or not checkpoint_manager.enabled:
        return
    # `progress` is the minimal cursor used by stage timelines.
    progress = {
        "block_index": block_index,
        "epoch": epoch,
        "step": step,
        "in_block": in_block,
    }
    # `state` extends progress with compatibility guards used at resume time.
    state = {
        **progress,
        "best_val_loss": best_val_loss,
        "early_stop_flag": early_stop_flag,
        "use_ring_buffer": use_ring_buffer,
        "world_size": get_world_size(),
        "model_id": getattr(model, "model_id", None),
        "wbits_config": wbits_config,
    }
    if is_main_process():
        # Rank-0 is the single writer for checkpoint files.
        # Other ranks only synchronize via barrier at the end of this helper.
        snapshot_root = None
        if (
            provider_state is None
            and not use_ring_buffer
            and checkpoint_root is not None
            and isinstance(provider, CachedDatasetProvider)
        ):
            # Cached-provider mode needs an explicit dataset snapshot directory so
            # dataloading state can be reconstructed without recapturing activations.
            phase = provider_phase or ("pre" if in_block else "post")
            snapshot_root = _checkpoint_dataset_dir(
                checkpoint_root, block_index, epoch, step, phase
            )
            provider_state = _build_cached_provider_state(provider, snapshot_root, phase)
        elif provider_state is not None:
            snapshot_root_raw = provider_state.get("snapshot_root")
            if isinstance(snapshot_root_raw, str) and snapshot_root_raw:
                snapshot_root = Path(snapshot_root_raw)
        # Payload intentionally contains both boundary-level state (full model)
        # and optional in-block state (optimizer/scheduler/scaler) so the same
        # file format supports coarse and fine-grained resume.
        payload = {
            "version": CHECKPOINT_PAYLOAD_VERSION,
            "state": state,
            "model_state": model.model.state_dict(),
            "qlayer_state": qlayer_core.state_dict() if qlayer_core is not None else None,
            "qlayer_training": qlayer_core.training if qlayer_core is not None else None,
            "teacher_state": teacher_layer.state_dict() if teacher_layer is not None else None,
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "quant_scheduler_state": quant_scheduler.state_dict()
            if quant_scheduler is not None
            else None,
            "weight_scheduler_state": weight_scheduler.state_dict()
            if weight_scheduler is not None
            else None,
            "loss_scaler_state": loss_scaler.state_dict() if loss_scaler is not None else None,
            "rng_state": capture_rng_state(device_obj),
            "provider_state": provider_state,
        }
        filename = f"block_{block_index}_epoch_{epoch}_step_{step}.pt"
        checkpoint_manager.save_checkpoint(
            stage=CHECKPOINT_STAGE,
            filename=filename,
            payload=payload,
            status=status,
            progress=progress,
        )
        if snapshot_root is not None and checkpoint_root is not None:
            # Keep only the newest cached dataset snapshot to bound disk usage.
            _prune_checkpoint_datasets(checkpoint_root, snapshot_root)
    # Ensure all ranks observe a consistent "checkpoint is now durable" boundary.
    barrier()


def _run_block_training(
    *,
    block_index: int,
    config: BlockAPConfigRuntime,
    qlayer_core,
    qlayer_train,
    teacher_layer,
    provider,
    local_train_batches: int,
    resume_block: bool,
    resume_state: BlockAPResumeState | None,
    device_obj: torch.device,
    dtype: torch.dtype,
    distributed: bool,
    checkpoint_manager: CheckpointManager | None,
    checkpoint_root: Path | None,
    model,
    wbits_config,
    use_ring_buffer: bool,
) -> None:
    """Run per-block optimization epochs, including optional mid-epoch checkpoints."""

    if config.epochs <= 0:
        return

    loss_func = torch.nn.MSELoss()
    with torch.no_grad():
        qlayer_core.float()
        if teacher_layer is not None:
            teacher_layer.float()
    assert config.quant_lr > 0 or config.weight_lr > 0
    total_training_iteration = config.epochs * local_train_batches
    (
        optimizer,
        quant_scheduler,
        weight_scheduler,
        quant_index,
        weight_index,
    ) = _build_optim_and_schedulers(
        qlayer_core, total_training_iteration, config, device_obj
    )
    loss_scaler = NativeScalerWithGradNormCount(device_obj)
    if resume_block:
        # Resume restore order matters:
        # 1) optimizer state (contains moment estimates),
        # 2) scheduler state (or replay steps if missing),
        # 3) scaler state for AMP stability,
        # 4) epoch/step cursor + running early-stop state.
        if resume_state and resume_state.optimizer_state is not None:
            optimizer.load_state_dict(resume_state.optimizer_state)
            _move_optimizer_state(optimizer, device_obj)
        if (
            resume_state
            and resume_state.quant_scheduler_state is not None
            and quant_scheduler is not None
        ):
            quant_scheduler.load_state_dict(resume_state.quant_scheduler_state)
        if (
            resume_state
            and resume_state.weight_scheduler_state is not None
            and weight_scheduler is not None
        ):
            weight_scheduler.load_state_dict(resume_state.weight_scheduler_state)
        if resume_state and resume_state.scaler_state is not None:
            loss_scaler.load_state_dict(resume_state.scaler_state)
        best_val_loss = (
            float(resume_state.best_val_loss)
            if resume_state and resume_state.best_val_loss is not None
            else 1e6
        )
        early_stop_flag = resume_state.early_stop_flag if resume_state else 0
        start_epoch = resume_state.epoch if resume_state else 0
        start_step = resume_state.step if resume_state else 0
        global_step = start_epoch * local_train_batches + start_step
        if (
            quant_scheduler is not None
            and (resume_state is None or resume_state.quant_scheduler_state is None)
        ):
            # Backward-compatible recovery when older checkpoints did not persist
            # scheduler state: replay scheduler.step() calls to reach same LR.
            for _ in range(global_step):
                quant_scheduler.step()
            if quant_index is not None:
                optimizer.param_groups[quant_index]["lr"] = (
                    quant_scheduler.get_last_lr()[0]
                )
        if (
            weight_scheduler is not None
            and (resume_state is None or resume_state.weight_scheduler_state is None)
        ):
            for _ in range(global_step):
                weight_scheduler.step()
            if weight_index is not None:
                optimizer.param_groups[weight_index]["lr"] = (
                    weight_scheduler.get_last_lr()[0]
                )
    else:
        best_val_loss = 1e6
        early_stop_flag = 0
        start_epoch = 0
        start_step = 0

    for epoch in range(start_epoch, config.epochs):
        loss_list = []
        norm_list = []
        start_time = time.time()
        chunk_training_aborted = False

        step_start = start_step if epoch == start_epoch else 0
        for step_idx, (quant_inps, fp_inps) in enumerate(
            provider.iter_train_pairs(block_index, teacher_layer)
        ):
            if step_idx < step_start:
                continue
            (
                attention_mask_batch,
                position_ids_batch,
                position_embeddings,
                position_embeddings_global,
                position_embeddings_local,
            ) = provider.attention_metadata
            with _autocast_context(device_obj, dtype):
                input = quant_inps.to(device_obj)
                label = fp_inps.to(device_obj)
                cache_position = torch.arange(input.shape[1], device=device_obj)
                quant_out = _layer_hidden_states(
                    qlayer_train(
                        input,
                        attention_mask=attention_mask_batch,
                        position_ids=position_ids_batch,
                        position_embeddings=position_embeddings,
                        position_embeddings_global=position_embeddings_global,
                        position_embeddings_local=position_embeddings_local,
                        cache_position=cache_position,
                        use_cache=False,
                    )
                )
                reconstruction_loss = loss_func(label, quant_out.to(torch.float32))
                loss = reconstruction_loss
            if not math.isfinite(loss.item()):
                logger.info("Loss is NaN, stopping training")
                chunk_training_aborted = True
                break
            loss_list.append(reconstruction_loss.detach().cpu())
            optimizer.zero_grad()
            norm = loss_scaler(
                loss,
                optimizer,
                clip_grad=config.clip_grad,
                parameters=trainable_parameters(qlayer_core),
            )
            norm_list.append(norm.cpu())
            if quant_scheduler is not None and quant_index is not None:
                quant_scheduler.step()
                optimizer.param_groups[quant_index]["lr"] = (
                    quant_scheduler.get_last_lr()[0]
                )
            if weight_scheduler is not None and weight_index is not None:
                weight_scheduler.step()
                optimizer.param_groups[weight_index]["lr"] = (
                    weight_scheduler.get_last_lr()[0]
                )
            if (
                CHECKPOINT_SAVE_EVERY_N_STEPS > 0
                and (step_idx + 1) % CHECKPOINT_SAVE_EVERY_N_STEPS == 0
            ):
                # Mid-epoch checkpoint stores the "next step cursor" explicitly.
                # On restart we continue from step+1 and avoid replaying this batch.
                _save_block_ap_checkpoint(
                    checkpoint_manager=checkpoint_manager,
                    checkpoint_root=checkpoint_root,
                    provider=provider,
                    use_ring_buffer=use_ring_buffer,
                    model=model,
                    wbits_config=wbits_config,
                    device_obj=device_obj,
                    block_index=block_index,
                    epoch=epoch,
                    step=step_idx + 1,
                    in_block=True,
                    qlayer_core=qlayer_core,
                    teacher_layer=teacher_layer,
                    optimizer=optimizer,
                    quant_scheduler=quant_scheduler,
                    weight_scheduler=weight_scheduler,
                    loss_scaler=loss_scaler,
                    provider_state=_provider_state_for_checkpoint(provider, use_ring_buffer),
                    provider_phase="pre",
                    best_val_loss=best_val_loss,
                    early_stop_flag=early_stop_flag,
                )
        if chunk_training_aborted:
            break

        val_loss_list = []
        if provider.num_val_batches > 0:
            with torch.no_grad():
                for quant_inps, fp_inps in provider.iter_val_pairs(
                    block_index, teacher_layer
                ):
                    (
                        attention_mask_batch,
                        position_ids_batch,
                        position_embeddings,
                        position_embeddings_global,
                        position_embeddings_local,
                    ) = provider.attention_metadata
                    with _autocast_context(device_obj, dtype):
                        input = quant_inps.to(device_obj)
                        label = fp_inps.to(device_obj)
                        cache_position = torch.arange(input.shape[1], device=device_obj)
                        quant_out = _layer_hidden_states(
                            qlayer_core(
                                input,
                                attention_mask=attention_mask_batch,
                                position_ids=position_ids_batch,
                                position_embeddings=position_embeddings,
                                position_embeddings_global=position_embeddings_global,
                                position_embeddings_local=position_embeddings_local,
                                cache_position=cache_position,
                                use_cache=False,
                            )
                        )
                        reconstruction_loss = loss_func(label, quant_out.to(torch.float32))
                    val_loss_list.append(reconstruction_loss.cpu())

        train_mean_num = min(len(loss_list), 64) if loss_list else 0
        loss_mean = (
            torch.stack(loss_list)[-train_mean_num:].mean()
            if train_mean_num
            else torch.tensor(0.0)
        )
        val_loss_mean = (
            torch.stack(val_loss_list).mean() if val_loss_list else torch.tensor(0.0)
        )
        norm_mean = torch.stack(norm_list).mean() if norm_list else torch.tensor(0.0)
        if distributed:
            val_loss_mean = all_reduce_mean(val_loss_mean.to(device_obj)).cpu()
            loss_mean = all_reduce_mean(loss_mean.to(device_obj)).cpu()
            norm_mean = all_reduce_mean(norm_mean.to(device_obj)).cpu()
        else:
            val_loss_mean = val_loss_mean.cpu()
            loss_mean = loss_mean.cpu()
            norm_mean = norm_mean.cpu()
        max_memory_mb = (
            torch.cuda.max_memory_allocated(device_obj) / 1024**2
            if device_obj.type == "cuda"
            else 0.0
        )
        logger.info(
            f"blocks {block_index} epoch {epoch} recon_loss:{loss_mean} val_loss:{val_loss_mean} "
            f"norm:{norm_mean:.8f} max memory_allocated {max_memory_mb} time {time.time() - start_time}"
        )
        val_loss_scalar = float(val_loss_mean.item())
        if val_loss_scalar < best_val_loss:
            best_val_loss = val_loss_scalar
        else:
            early_stop_flag += 1
        if (
            CHECKPOINT_SAVE_EVERY_N_EPOCHS > 0
            and (epoch + 1) % CHECKPOINT_SAVE_EVERY_N_EPOCHS == 0
        ):
            # Epoch checkpoints use epoch+1, step=0 so resume begins at the
            # next epoch boundary with deterministic scheduler progression.
            _save_block_ap_checkpoint(
                checkpoint_manager=checkpoint_manager,
                checkpoint_root=checkpoint_root,
                provider=provider,
                use_ring_buffer=use_ring_buffer,
                model=model,
                wbits_config=wbits_config,
                device_obj=device_obj,
                block_index=block_index,
                epoch=epoch + 1,
                step=0,
                in_block=True,
                qlayer_core=qlayer_core,
                teacher_layer=teacher_layer,
                optimizer=optimizer,
                quant_scheduler=quant_scheduler,
                weight_scheduler=weight_scheduler,
                loss_scaler=loss_scaler,
                provider_state=_provider_state_for_checkpoint(provider, use_ring_buffer),
                provider_phase="pre",
                best_val_loss=best_val_loss,
                early_stop_flag=early_stop_flag,
            )
        if config.early_stop > 0 and early_stop_flag >= config.early_stop:
            break
    optimizer.zero_grad()
    del optimizer


def block_ap(
    model,
    config,
    pad_token_id,
    wbits_config,
    trainloader,
    valloader,
    device,
    output_dir=None,
):
    logger.info("Starting ...")
    config = BlockAPConfigRuntime.from_config(config)
    if IN_MEMORY_CACHE and config.off_load_to_disk:
        logger.info(
            "Forcing in-memory cache for Block-AP (off_load_to_disk disabled)."
        )
        config.off_load_to_disk = False
    if config.off_load_to_disk:
        logger.info(
            "offload the training dataset to disk, saving CPU memory, but may slowdown the training due to additional I/O..."
        )
    # enable_distributed only opts into distributed init; it is a no-op unless the launcher
    # sets WORLD_SIZE > 1 and init_distributed_if_needed() is called below.
    resolved_device = (
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device_obj = torch.device(resolved_device)
    dtype = _ensure_torch_dtype(config.target_dtype)

    # Initialize distributed if requested by launcher.
    init_distributed_if_needed()
    distributed = is_distributed()
    local_rank = get_local_rank()
    if distributed and device_obj.type == "cuda":
        # Pin each process to its local GPU to avoid device contention.
        device_obj = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device_obj)

    use_cache = model.model_config.use_cache
    model.model.config.use_cache = False

    layers = model.layers
    model.embedding = model.embedding.to(device=device_obj, dtype=dtype)
    model.model_norm = model.model_norm.to(device=device_obj, dtype=dtype)
    if hasattr(model, "rope"):
        model.rope = model.rope.to(device_obj)
    layers[0] = layers[0].to(device=device_obj, dtype=dtype)

    if model.is_multimodal:
        vision_module = model.get_vision_module()
        if vision_module is not None:
            vision_module.to(device=device_obj, dtype=dtype)

    train_mem_limit = config.train_size_in_memory
    use_ring_buffer = (
        train_mem_limit is not None
        and train_mem_limit > 0
        and train_mem_limit < config.train_size
    )
    if use_ring_buffer and config.off_load_to_disk:
        logger.info(
            "Ignoring off_load_to_disk because ring-buffer mode streams data on the fly."
        )
    if use_ring_buffer:
        mem_limit = (
            train_mem_limit if train_mem_limit is not None else config.train_size
        )
        logger.info(
            "Ring-buffer calibration enabled: keeping %d samples in memory (total=%d).",
            mem_limit,
            config.train_size,
        )

    checkpoint_root = None
    checkpoint_manager = None
    resume_state: BlockAPResumeState | None = None

    if CHECKPOINT_ENABLED:
        # Block-AP checkpoints are namespaced by run shape (model/dataset/sample sizes)
        # to avoid accidental cross-run resume collisions.
        checkpoint_root = _checkpoint_root(config, model, output_dir=output_dir)
        checkpoint_manager = CheckpointManager(
            root=checkpoint_root,
            algorithm=CHECKPOINT_STAGE,
            config=config,
            enabled=True,
            resume=CHECKPOINT_RESUME,
        )
        # Load + validate a single resume object before any providers/modules are built.
        # This keeps resume branching localized and easier to reason about.
        resume_state = _load_valid_resume_state(
            checkpoint_manager=checkpoint_manager,
            use_ring_buffer=use_ring_buffer,
            wbits_config=wbits_config,
            model=model,
        )
        if resume_state is not None:
            logger.info(
                "Resuming Block-AP from checkpoint at block=%d epoch=%d step=%d (in_block=%s).",
                resume_state.start_block_index,
                resume_state.epoch,
                resume_state.step,
                resume_state.in_block,
            )

    # If resume is valid, restore quantized module structure + RNG before provider
    # creation so downstream batch iteration and optimizer behavior are deterministic.
    _restore_model_from_resume_state(
        resume_state=resume_state,
        model=model,
        layers=layers,
        wbits_config=wbits_config,
        config=config,
        device_obj=device_obj,
    )

    if use_ring_buffer:
        provider = RingBufferProvider(
            model=model,
            config=config,
            pad_token_id=pad_token_id,
            trainloader=trainloader,
            valloader=valloader,
            device_obj=device_obj,
            dtype=dtype,
        )
    else:
        provider = CachedDatasetProvider(
            model=model,
            config=config,
            pad_token_id=pad_token_id,
            trainloader=trainloader,
            valloader=valloader,
            device_obj=device_obj,
            dtype=dtype,
            resume_state=resume_state.provider_state if resume_state else None,
        )

    if resume_state and resume_state.provider_state:
        # Ring-buffer providers do not carry cached tensors, but still require
        # attention metadata to replay forward passes consistently after resume.
        if resume_state.provider_state.get("mode") == "ring_buffer" and use_ring_buffer:
            _apply_ring_buffer_provider_state(
                provider, resume_state.provider_state, device_obj
            )

    start_block_index = resume_state.start_block_index if resume_state else 0

    if start_block_index >= len(layers):
        logger.info("Checkpoint indicates all blocks completed; skipping Block-AP.")
        provider.cleanup()
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        model.model_config.use_cache = use_cache
        return model

    local_train_batches = provider.local_num_train_batches
    local_train_batches = max(1, local_train_batches)

    if resume_state:
        # Normalize serialized step cursor into current local epoch/step bounds.
        # This protects resume when world-size or shard geometry changed and
        # the serialized cursor exceeds local batches for the current rank.
        resume_state.normalize_step_for_local_batches(local_train_batches)

    for block_index in tqdm(range(start_block_index, len(layers))):
        # "resume_block" is true only for the first block being resumed in-place.
        resume_block = (
            resume_state is not None
            and resume_state.in_block
            and block_index == start_block_index
        )
        mode = "ring buffer" if use_ring_buffer else "cache"
        logger.info(f"=== Start quantize blocks {block_index} ({mode})===")
        layer = layers[block_index].to(device=device_obj, dtype=dtype)
        layers[block_index] = layer
        qlayer_core = _build_quant_layer(
            layer, block_index, wbits_config, config, device_obj
        )
        if resume_block and resume_state and resume_state.qlayer_state is not None:
            qlayer_core.float()
            qlayer_core.load_state_dict(resume_state.qlayer_state)
            if resume_state.qlayer_training is not None:
                qlayer_core.train(bool(resume_state.qlayer_training))
        qlayer_train = qlayer_core
        if distributed and device_obj.type == "cuda":
            # Wrap the per-block module for multi-GPU gradient sync.
            qlayer_train = DDP(
                qlayer_core,
                device_ids=[device_obj],
                output_device=device_obj,
                find_unused_parameters=False,
            )

        teacher_layer = None
        if use_ring_buffer:
            teacher_layer = copy.deepcopy(qlayer_core)
            teacher_layer.to(device_obj)
            set_quant_state(teacher_layer, weight_quant=False)
            if resume_block and resume_state and resume_state.teacher_state is not None:
                teacher_layer.float()
                teacher_layer.load_state_dict(resume_state.teacher_state)
            for param in teacher_layer.parameters():
                param.requires_grad_(False)

        if not (resume_block and isinstance(provider, CachedDatasetProvider)):
            provider.prepare_block(qlayer_core, block_index, teacher_layer)
        set_quant_state(qlayer_core, weight_quant=True)

        if (
            CHECKPOINT_SAVE_PRE_BLOCK
            and checkpoint_manager is not None
            and checkpoint_manager.enabled
            and config.epochs > 0
            and not resume_block
        ):
            # Optional guard checkpoint right before per-block optimization begins.
            # This provides a safe recovery point after expensive provider prep.
            _save_block_ap_checkpoint(
                checkpoint_manager=checkpoint_manager,
                checkpoint_root=checkpoint_root,
                provider=provider,
                use_ring_buffer=use_ring_buffer,
                model=model,
                wbits_config=wbits_config,
                device_obj=device_obj,
                block_index=block_index,
                epoch=0,
                step=0,
                in_block=True,
                qlayer_core=qlayer_core,
                teacher_layer=teacher_layer,
                provider_state=_provider_state_for_checkpoint(
                    provider, use_ring_buffer
                ),
                provider_phase="pre",
            )

        _run_block_training(
            block_index=block_index,
            config=config,
            qlayer_core=qlayer_core,
            qlayer_train=qlayer_train,
            teacher_layer=teacher_layer,
            provider=provider,
            local_train_batches=local_train_batches,
            resume_block=resume_block,
            resume_state=resume_state,
            device_obj=device_obj,
            dtype=dtype,
            distributed=distributed,
            checkpoint_manager=checkpoint_manager,
            checkpoint_root=checkpoint_root,
            model=model,
            wbits_config=wbits_config,
            use_ring_buffer=use_ring_buffer,
        )

        qlayer_to_save = qlayer_core.float()
        quant_inplace(qlayer_to_save)
        set_quant_state(qlayer_to_save, weight_quant=False)

        provider.post_block(qlayer_to_save, block_index)

        qlayer_to_save = qlayer_to_save.to(dtype=dtype)
        _maybe_convert_real_quant(qlayer_to_save, config)
        layers[block_index] = qlayer_to_save.to("cpu")
        if CHECKPOINT_SAVE_ON_BLOCK_END and checkpoint_manager is not None and checkpoint_manager.enabled:
            # Canonical checkpoint emitted after a block is fully quantized/applied.
            # The next block index is saved as cursor so restart never replays an
            # already-committed block conversion.
            status = StageStatus.COMPLETED if block_index == len(layers) - 1 else None
            _save_block_ap_checkpoint(
                checkpoint_manager=checkpoint_manager,
                checkpoint_root=checkpoint_root,
                provider=provider,
                use_ring_buffer=use_ring_buffer,
                model=model,
                wbits_config=wbits_config,
                device_obj=device_obj,
                block_index=block_index + 1,
                epoch=0,
                step=0,
                in_block=False,
                provider_state=_provider_state_for_checkpoint(provider, use_ring_buffer),
                provider_phase="post",
                status=status,
            )
        if teacher_layer is not None:
            del teacher_layer
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    provider.cleanup()
    if device_obj.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    model.model_config.use_cache = use_cache
    barrier()
    return model
