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

from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import ProcessorMixin

from GenAIQuant.logger import logger
from GenAIQuant.utils.dataset_utils_vl import get_vl_dataset

from .config import Stage2ProjectorConfig
from .quant_utils import (
    freeze_module,
    iter_weight_params,
    set_quant_state,
    unfreeze_module,
    wrap_module_with_quant_linears,
)


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _flatten_batches(
    samples: Iterable[tuple[dict[str, torch.Tensor], object]],
) -> list[dict[str, torch.Tensor]]:
    return [b for b, _ in samples]


def _collect_pixel_values(batch: dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    for key in ("pixel_values", "pixel_values_videos"):
        if key in batch and isinstance(batch[key], torch.Tensor):
            return batch[key]
    return None


def _extract_visual_output(output) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Pull the merged-token tensor (and any deepstack features) out of the visual tower's output.

    Newer Qwen3-VL returns a ``BaseModelOutputWithDeepstackFeatures`` dataclass
    with at least ``last_hidden_state`` and (optionally) ``deepstack_features``.
    Older builds returned a raw tensor or a tuple. This helper normalises all
    of those to ``(main_embed_tensor, [deepstack_tensors...])`` so the rest of
    Stage 2 can use ``.shape``, MSE, etc. directly.
    """
    deepstack: list[torch.Tensor] = []
    main: torch.Tensor | None = None

    if isinstance(output, torch.Tensor):
        main = output
    elif isinstance(output, (tuple, list)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            main = first
            for x in output[1:]:
                if isinstance(x, torch.Tensor):
                    deepstack.append(x)
                elif isinstance(x, (list, tuple)):
                    deepstack.extend(t for t in x if isinstance(t, torch.Tensor))
    else:
        # HuggingFace ModelOutput dataclass: try the common attribute names.
        for attr in ("last_hidden_state", "image_embeds", "hidden_states"):
            v = getattr(output, attr, None)
            if isinstance(v, torch.Tensor):
                main = v
                break
            if isinstance(v, (list, tuple)) and v and isinstance(v[-1], torch.Tensor):
                main = v[-1]
                break
        # Deepstack feature attribute (Qwen3-VL specific name observed in the wild).
        for attr in ("deepstack_features", "deepstack_hidden_states"):
            v = getattr(output, attr, None)
            if isinstance(v, (list, tuple)):
                deepstack.extend(t for t in v if isinstance(t, torch.Tensor))
                break

    if main is None:
        raise RuntimeError(
            f"Stage 2: could not extract a tensor from the visual tower's "
            f"output of type {type(output).__name__}. Inspect the output "
            f"object -> likely a new HF VLM ModelOutput variant we have not "
            f"taught _extract_visual_output to recognise yet."
        )
    return main, deepstack


def _project_via_visual(
    model: nn.Module, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run the visual tower + merger end-to-end on a batch.

    Returns ``(main_image_embed, [deepstack_features...])``. The visual tower's
    raw return may be a tensor, a tuple, or a HuggingFace ``ModelOutput``
    dataclass (Qwen3-VL uses ``BaseModelOutputWithDeepstackFeatures``);
    ``_extract_visual_output`` normalises across all three.
    """
    pixel_values = _collect_pixel_values(batch)
    if pixel_values is None:
        raise RuntimeError("Stage 2 expects 'pixel_values' in the batch")

    visual = model.visual if hasattr(model, "visual") else model.model.visual
    grid_thw = batch.get("image_grid_thw")
    if grid_thw is None:
        grid_thw = batch.get("video_grid_thw")
    if grid_thw is not None:
        raw = visual(pixel_values, grid_thw=grid_thw)
    else:
        raw = visual(pixel_values)
    return _extract_visual_output(raw)


def run_stage2_projector_alignment(
    *,
    student_model: nn.Module,
    teacher_model: nn.Module,
    processor: ProcessorMixin,
    config: Stage2ProjectorConfig,
    device: torch.device,
    output_dir: Optional[str] = None,
) -> None:
    """Train the visual merger of ``student_model`` to match the teacher.

    Args:
        student_model: VLM with a (Stage-1-quantised) ViT frozen inside.
        teacher_model: full-precision reference VLM.
        processor: HF processor (used by the dataloader and tokenizer alike).
        config: Stage2ProjectorConfig.
        device: training device.
    """
    if not config.enabled:
        logger.info("vlm_distillation.stage2: disabled, skipping")
        return

    logger.info("vlm_distillation.stage2: starting projector alignment")

    student_visual = (
        student_model.visual if hasattr(student_model, "visual") else student_model.model.visual
    )
    teacher_visual = (
        teacher_model.visual if hasattr(teacher_model, "visual") else teacher_model.model.visual
    )

    # Freeze everything in the student except the projector / merger.
    freeze_module(student_model)
    freeze_module(teacher_model)

    if hasattr(student_visual, "merger"):
        projector = student_visual.merger
    else:
        raise AttributeError("Student visual tower has no 'merger' attribute")
    unfreeze_module(projector)

    if config.quantize_projector:
        wrap_module_with_quant_linears(projector, config.projector_quant)
        set_quant_state(projector, weight_quant=True)

    # Pre-process calibration data.
    train_samples, val_samples = get_vl_dataset(
        processor=processor,
        dataset_name=config.dataset_name,
        train_size=config.train_size,
        val_size=config.val_size,
        seed=config.seed,
    )
    train_batches = _flatten_batches(train_samples)
    val_batches = _flatten_batches(val_samples)
    if not train_batches:
        logger.warning("vlm_distillation.stage2: empty training set, skipping stage")
        return

    optimiser = torch.optim.AdamW(
        iter_weight_params(projector),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    teacher_model.eval()
    student_model.train()
    projector.train()

    global_step = 0
    for epoch in range(config.epochs):
        # Mini-batching: the dataset utility yields pre-batched dicts (typically batch=1).
        # We pull config.batch_size of them and stack on dim 0.
        bs = max(config.batch_size, 1)
        for start in range(0, len(train_batches), bs):
            chunk = train_batches[start : start + bs]
            if not chunk:
                continue
            # Treat each pre-batched dict as a mini-batch; gradients accumulate per chunk.
            optimiser.zero_grad()
            chunk_loss_value = 0.0
            for batch in chunk:
                batch = _move_batch_to_device(batch, device)

                with torch.no_grad():
                    teacher_embeds, teacher_deepstack = _project_via_visual(
                        teacher_model, batch
                    )

                student_embeds, student_deepstack = _project_via_visual(
                    student_model, batch
                )

                if student_embeds.shape != teacher_embeds.shape:
                    raise RuntimeError(
                        "Stage 2 shape mismatch (main embed): student %s vs teacher %s"
                        % (tuple(student_embeds.shape), tuple(teacher_embeds.shape))
                    )

                feature_loss = F.mse_loss(student_embeds.float(), teacher_embeds.float())

                # Deepstack outputs feed into the LLM at specific layer
                # indices; we want the student's deepstack-merger outputs to
                # match the teacher's too. Add a per-deepstack MSE term.
                ds_loss = teacher_embeds.new_zeros(())
                pairs = min(len(student_deepstack), len(teacher_deepstack))
                for i in range(pairs):
                    s_ds, t_ds = student_deepstack[i], teacher_deepstack[i]
                    if s_ds.shape == t_ds.shape:
                        ds_loss = ds_loss + F.mse_loss(s_ds.float(), t_ds.float())
                if pairs > 0:
                    ds_loss = ds_loss / pairs
                    feature_loss = feature_loss + ds_loss

                loss = config.feature_loss_weight * feature_loss

                if config.align_llm_input_weight > 0.0:
                    # Cheap additional anchor: align the L2-normalized embeddings,
                    # which proxies for "the LLM input distribution looks the same".
                    s = F.normalize(student_embeds.float(), dim=-1)
                    t = F.normalize(teacher_embeds.float(), dim=-1)
                    loss = loss + config.align_llm_input_weight * (1.0 - (s * t).sum(-1).mean())

                (loss / max(len(chunk), 1)).backward()
                chunk_loss_value += float(loss.item())

            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(iter_weight_params(projector), config.grad_clip)
            optimiser.step()
            global_step += 1

            if global_step % 20 == 0:
                logger.info(
                    "vlm_distillation.stage2: epoch=%d step=%d loss=%.6f",
                    epoch,
                    global_step,
                    chunk_loss_value / max(len(chunk), 1),
                )

        # End-of-epoch validation pass (cheap MSE on a few held-out batches).
        if val_batches:
            with torch.no_grad():
                val_loss = 0.0
                n = 0
                for batch in val_batches:
                    batch = _move_batch_to_device(batch, device)
                    t_main, _t_ds = _project_via_visual(teacher_model, batch)
                    s_main, _s_ds = _project_via_visual(student_model, batch)
                    val_loss += float(F.mse_loss(s_main.float(), t_main.float()).item())
                    n += 1
                logger.info(
                    "vlm_distillation.stage2: epoch=%d val_mse=%.6f",
                    epoch,
                    val_loss / max(n, 1),
                )

    logger.info("vlm_distillation.stage2: projector alignment done")
