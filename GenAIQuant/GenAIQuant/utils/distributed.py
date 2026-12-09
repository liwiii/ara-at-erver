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

import os
from enum import Enum
from typing import Any

import torch
import torch.distributed as dist

from GenAIQuant.logger import logger

_distributed_enabled: bool = False


def enable_distributed() -> None:
    """
    Opt-in to distributed initialization for the *current process*.

    Why this exists:
    - We often run under `torchrun`, but we don't want every process/subprocess
      to eagerly initialize `torch.distributed`.
    - `torchrun` sets env vars, but initialization is an explicit choice.

    Contract:
    - Calling this does **not** initialize anything by itself.
    - It simply allows `init_distributed_if_needed()` to proceed.
    """
    global _distributed_enabled
    _distributed_enabled = True


def _dist_available() -> bool:
    """
    Return True if `torch.distributed` can be used in this runtime.

    This checks *availability*, not whether the process group has been
    initialized. Use `is_distributed()` for that.
    """

    return dist is not None and dist.is_available()


class DistributedBackend(str, Enum):
    """
    Backends supported by `torch.distributed` in this repo.

    - NCCL: GPU-focused backend (recommended for multi-GPU runs)
    - GLOO: CPU backend (fallback when CUDA is not available)
    """

    NCCL = "nccl"
    GLOO = "gloo"


class DistributedEnvVar(Enum):
    """
    Typed wrapper around env vars that `torchrun` commonly sets.

    Defaults preserve "single-process by default" semantics when these env vars
    are not present.
    """

    WORLD_SIZE = ("WORLD_SIZE", 1)
    RANK = ("RANK", 0)
    LOCAL_RANK = ("LOCAL_RANK", 0)

    def __init__(self, key: str, default: int):
        self.key = key
        self.default = default


def _get_env_int(
    var: DistributedEnvVar,
    *,
    fallback: DistributedEnvVar | None = None,
    min_value: int = 0,
) -> int:
    """
    Parse a distributed env var as `int`, with validation and optional fallback.

    Args:
        var: The primary env var to read.
        fallback: Secondary env var to read when `var` is unset.
        min_value: Minimum allowed integer value (inclusive).

    Raises:
        ValueError: if the env var exists but is not an integer, or violates
        `min_value`.
    """
    raw = os.environ.get(var.key)
    if raw is None and fallback is not None:
        raw = os.environ.get(fallback.key)
    if raw is None:
        value = var.default
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid {var.key} environment value {raw!r}; expected an integer "
                f">= {min_value}."
            ) from exc
    if value < min_value:
        raise ValueError(
            f"Invalid {var.key} environment value {value}; expected >= {min_value}."
        )
    return value


def init_distributed_if_needed(backend: str | DistributedBackend = "nccl") -> bool:
    """
    Initialize torch.distributed if WORLD_SIZE > 1.

    This is the "gate" that turns a `torchrun` launch into an initialized
    distributed process group. It will return False and do nothing when:

    - `enable_distributed()` was not called in this process
    - `torch.distributed` is unavailable
    - the process group was already initialized
    - `WORLD_SIZE <= 1` (single-process execution)

    Backend selection:
    - Defaults to NCCL (fastest for GPUs).
    - Falls back to GLOO when CUDA isn't available.

    Device pinning:
    - For NCCL runs we call `torch.cuda.set_device(LOCAL_RANK)` so each rank uses
      its own GPU by default. Algorithms may also construct device strings, but
      should keep this local-rank pinning invariant.

    Returns:
        bool: True when distributed mode is active after this call.
    """
    if not _distributed_enabled:
        return False
    if not _dist_available():
        return False
    if dist.is_initialized():
        return True
    world_size = _get_env_int(DistributedEnvVar.WORLD_SIZE, min_value=1)
    if world_size <= 1:
        return False
    rank = _get_env_int(DistributedEnvVar.RANK, min_value=0)
    if rank >= world_size:
        raise ValueError(
            f"Invalid {DistributedEnvVar.RANK.key}={rank}; must be < "
            f"{DistributedEnvVar.WORLD_SIZE.key}={world_size}."
        )
    local_rank = get_local_rank()
    if isinstance(backend, DistributedBackend):
        backend = backend.value
    if backend == DistributedBackend.NCCL.value and not torch.cuda.is_available():
        # NCCL requires CUDA. In CPU-only environments, use a CPU backend.
        backend = DistributedBackend.GLOO.value
    if backend == DistributedBackend.NCCL.value and torch.cuda.is_available():
        # Bind this process to its local GPU.
        torch.cuda.set_device(local_rank)
    logger.info("Initializing distributed backend: %s", backend)
    init_kwargs = {"backend": backend}
    if "RANK" in os.environ:
        init_kwargs["rank"] = rank
    if "WORLD_SIZE" in os.environ:
        init_kwargs["world_size"] = world_size
    if backend == "nccl":
        # Newer PyTorch supports `device_id` to reduce extra CUDA calls in init.
        init_kwargs["device_id"] = local_rank
    try:
        dist.init_process_group(**init_kwargs)
    except TypeError:
        # Older PyTorch versions do not accept `device_id`; retry without it.
        init_kwargs.pop("device_id", None)
        dist.init_process_group(**init_kwargs)
    return True


def is_distributed() -> bool:
    """
    Return True when `torch.distributed` is initialized with `world_size > 1`.

    Prefer this over checking `WORLD_SIZE` directly because env vars can exist
    without the process group being initialized (by design).
    """
    if not _dist_available() or not dist.is_initialized():
        return False
    return dist.get_world_size() > 1


def get_world_size() -> int:
    """
    Return world size, preferring the initialized process group when available.

    When not initialized, this falls back to `WORLD_SIZE` (default 1).
    """
    if _dist_available() and dist.is_initialized():
        return dist.get_world_size()
    return _get_env_int(DistributedEnvVar.WORLD_SIZE, min_value=1)


def get_rank() -> int:
    """
    Return rank, preferring the initialized process group when available.

    When not initialized, this falls back to `RANK` (default 0).
    """
    if _dist_available() and dist.is_initialized():
        return dist.get_rank()
    return _get_env_int(DistributedEnvVar.RANK, min_value=0)


def get_local_rank() -> int:
    """
    Return local rank (GPU index local to this node).

    `torchrun` typically sets `LOCAL_RANK`. If it's missing, we fall back to
    `RANK` for robustness with custom launchers.
    """
    return _get_env_int(
        DistributedEnvVar.LOCAL_RANK,
        fallback=DistributedEnvVar.RANK,
        min_value=0,
    )


def is_main_process() -> bool:
    """
    Return True when current process rank is 0.

    Convention in this repo:
    - rank 0 performs "one-time" side effects (writing files, creating cache
      dirs, exporting artifacts).
    - other ranks do compute and synchronize with `barrier()`.
    """
    return get_rank() == 0


def barrier() -> None:
    """
    Synchronize all ranks when distributed is active.

    Use cases in this repo:
    - Ensure rank0 created output dirs before other ranks read/write.
    - Ensure all ranks finished a compute phase before moving on.

    Caveat:
    - Barriers are collectives. Do not use them in code paths where only a
      subset of ranks is executing (e.g. rank0-only long phases). In those cases
      you need a different rendezvous mechanism (MBQ uses file-based sync).
    """
    if is_distributed():
        dist.barrier()


def all_reduce(
    tensor: torch.Tensor,
    op: dist.ReduceOp | None = None,
) -> torch.Tensor:
    """
    All-reduce a tensor across ranks; no-op when not distributed.

    Important details:
    - This clones the input tensor before reducing so callers don't get an
      in-place modification surprise.
    - The tensor must be on a device compatible with the current backend:
      NCCL expects CUDA tensors; GLOO expects CPU tensors.
    """
    if not is_distributed():
        return tensor
    if op is None and _dist_available():
        op = dist.ReduceOp.SUM
    tensor = tensor.clone()
    dist.all_reduce(tensor, op=op)
    return tensor


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """
    All-reduce with mean across ranks; no-op when not distributed.

    Common usage:
    - Aggregate scalar losses/metrics so that logging and early-stop decisions
      match between single-GPU and multi-GPU runs.
    """
    if not is_distributed():
        return tensor
    reduced = all_reduce(tensor, op=dist.ReduceOp.SUM)
    reduced /= get_world_size()
    return reduced


def all_gather_object(obj: Any) -> list[Any]:
    """
    Gather Python objects across ranks; returns list with one entry per rank.

    Notes:
    - This uses `torch.distributed.all_gather_object`, which pickles objects.
      Keep objects small (configs/strings/metrics), not large tensors.
    - For tensor data, prefer tensor collectives (`all_reduce`, `all_gather`).
    """
    if not is_distributed():
        return [obj]
    output = [None for _ in range(get_world_size())]
    dist.all_gather_object(output, obj)
    return output


def cleanup_distributed() -> None:
    """
    Destroy the `torch.distributed` process group when initialized.

    Call this when you know you won't use distributed collectives anymore in the
    current process. This helps avoid NCCL shutdown warnings at exit.
    """
    if _dist_available() and dist.is_initialized():
        dist.destroy_process_group()


def clear_distributed_env() -> None:
    """
    Clear distributed-related environment variables from `os.environ`.

    This is used by orchestration code to ensure follow-up subprocesses run in
    single-rank mode even when the parent command was launched with `torchrun`.
    """
    for var in DistributedEnvVar:
        os.environ.pop(var.key, None)


def disable_distributed() -> None:
    """
    Fully disable distributed mode in the current process.

    Convenience helper:
    - destroy the process group (if initialized)
    - clear env vars so subsequent logic treats the run as single-process
    """
    cleanup_distributed()
    clear_distributed_env()
