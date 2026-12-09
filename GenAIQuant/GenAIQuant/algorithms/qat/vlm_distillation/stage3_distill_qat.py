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

from dataclasses import asdict
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import ProcessorMixin

from GenAIQuant.logger import logger
from GenAIQuant.utils.dataset_utils_vl import get_vl_dataset

from ..efficient_qat.quantizer.int_linear_fake import QuantLinear

from .asymmetric_clipping import apply_asymmetric_clipping
from .config import Stage3DistillConfig
from .losses import (
    DistillLossOutput,
    combine_distill_and_task,
    feature_mse_loss,
    select_distinctive_layers,
    teacher_confidence_gamma,
)
from .quant_utils import (
    bake_quant_into_weights,
    count_quant_linears,
    freeze_module,
    iter_quant_params,
    iter_weight_params,
    set_quant_state,
    wrap_module_with_quant_linears,
)


def _resolve_language_model(model: nn.Module) -> nn.Module:
    for attr_chain in (("model", "language_model"), ("language_model",)):
        node = model
        ok = True
        for attr in attr_chain:
            if not hasattr(node, attr):
                ok = False
                break
            node = getattr(node, attr)
        if ok:
            return node
    raise AttributeError("Could not locate the language model on the student VLM")


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


_IMAGE_TOKEN_NAMES = (
    "<|image_pad|>",
    "<|video_pad|>",
    "<image>",
    "<video>",
    "<img>",
    "<image_start>",
    "<image_end>",
    "<|vision_start|>",
    "<|vision_end|>",
)


def _collect_image_token_ids(processor) -> set[int]:
    """Look up all image-placeholder token ids the model uses.

    Returns the union of ``processor.tokenizer.convert_tokens_to_ids(...)``
    over a curated list of known VLM placeholder names plus anything the
    tokenizer reports via ``additional_special_tokens`` that looks visual.
    Missing tokens are silently dropped.
    """
    ids: set[int] = set()
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        return ids

    for name in _IMAGE_TOKEN_NAMES:
        tid = tok.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid != tok.unk_token_id and tid >= 0:
            ids.add(tid)

    # Catch tokens added by chat templates that mention image/vision.
    extras = getattr(tok, "additional_special_tokens", []) or []
    for token in extras:
        lname = token.lower()
        if any(needle in lname for needle in ("image", "vision", "video", "img")):
            tid = tok.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
    return ids


def _make_labels(
    input_ids: torch.Tensor,
    image_token_ids: set[int] | None = None,
    pad_token_id: int | None = None,
    ignore_value: int = -100,
) -> torch.Tensor:
    """Build next-token labels aligned to raw causal-LM logits.

    For a causal LM, ``logits[..., i, :]`` predicts the token at position
    ``i + 1``. The downstream loss functions (``task_ce_loss``,
    ``teacher_confidence_gamma``) consume ``(logits, labels)`` pairs WITHOUT
    doing the HF-style internal shift, so we must shift here:
        labels[..., i] = input_ids[..., i + 1]
    and pad the final position with ``ignore_value`` (no next token exists).

    For VLM inputs, ``input_ids`` contains hundreds of image-placeholder
    tokens that the LLM never predicts (they are replaced in-place by image
    embeddings). Including them in the CE / gamma estimate adds pure noise;
    mask any position whose TARGET token is a placeholder. Padding tokens are
    masked for the same reason (do not train the model to emit pad/EOS-pad).

    NOTE: this is the *fallback* used only when the dataset did not already
    attach proper supervised labels. The preferred path supervises only the
    assistant response (see ``_shift_dataset_labels``).
    """
    labels = input_ids.clone()
    if labels.dim() == 2:
        labels[:, :-1] = input_ids[:, 1:]
        labels[:, -1] = ignore_value
    if image_token_ids:
        for tid in image_token_ids:
            labels[labels == tid] = ignore_value
    if pad_token_id is not None:
        labels[labels == pad_token_id] = ignore_value
    return labels


def _shift_dataset_labels(
    labels: torch.Tensor, ignore_value: int = -100
) -> torch.Tensor:
    """Convert dataset-provided HF labels (``labels[i]`` aligned to ``input_ids[i]``,
    ``-100`` on non-supervised positions) into the loss convention used here
    (``labels[i]`` is the TARGET for ``logits[i]`` = the next token), since the
    loss functions do not shift internally. Prompt/pad/image masking already
    baked into the dataset labels is preserved by the shift.
    """
    shifted = labels.clone()
    if shifted.dim() == 2:
        shifted[:, :-1] = labels[:, 1:]
        shifted[:, -1] = ignore_value
    return shifted


def _resolve_pad_token_id(processor) -> int | None:
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        return None
    pad = getattr(tok, "pad_token_id", None)
    return pad if isinstance(pad, int) else None


def _flatten_pre_batched(samples) -> list[dict]:
    return [b for b, _ in samples]


def _student_forward(
    student: nn.Module,
    batch: dict,
    want_hidden_states: bool,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, ...]]]:
    outputs = student(
        **{k: v for k, v in batch.items() if k != "labels"},
        output_hidden_states=want_hidden_states,
        use_cache=False,
        return_dict=True,
    )
    return outputs.logits, (outputs.hidden_states if want_hidden_states else None)


def _teacher_device(teacher: nn.Module) -> torch.device:
    try:
        return next(teacher.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _move_inputs(batch: dict, target_device: torch.device) -> dict:
    """Move all tensor values to ``target_device`` (cheap when already there)."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.device != target_device:
            out[k] = v.to(target_device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def _teacher_forward(
    teacher: nn.Module,
    batch: dict,
    want_hidden_states: bool,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, ...]]]:
    teacher_dev = _teacher_device(teacher)
    teacher_batch = _move_inputs(
        {k: v for k, v in batch.items() if k != "labels"},
        teacher_dev,
    )
    outputs = teacher(
        **teacher_batch,
        output_hidden_states=want_hidden_states,
        use_cache=False,
        return_dict=True,
    )
    logits = outputs.logits
    hidden = outputs.hidden_states if want_hidden_states else None
    return logits, hidden


def run_stage3_distill_qat(
    *,
    student_model: nn.Module,
    teacher_model: nn.Module,
    processor: ProcessorMixin,
    config: Stage3DistillConfig,
    device: torch.device,
    output_dir: Optional[str] = None,
) -> None:
    """Quantise the LLM and train it under self-distillation.

    Args:
        student_model: VLM with frozen qViT and projector.
        teacher_model: full-precision reference.
        processor: HF processor used by the dataloader and tokenizer.
        config: Stage3DistillConfig.
        device: training device.
    """
    if not config.enabled:
        logger.info("vlm_distillation.stage3: disabled, skipping")
        return

    logger.info("vlm_distillation.stage3: starting distillation-enhanced QAT on the LLM")

    student_llm = _resolve_language_model(student_model)
    student_visual = (
        student_model.visual if hasattr(student_model, "visual") else student_model.model.visual
    )

    # Freeze ViT + projector + everything outside the LLM linears.
    freeze_module(student_visual)
    freeze_module(teacher_model)

    # Wrap every Linear inside the LLM with QuantLinear.
    wrap_module_with_quant_linears(student_llm, config.quant)

    # lm_head is a LEAF nn.Linear (not a container). We must NOT pass it to
    # wrap_module_with_quant_linears as the root -> that would call
    # set_op_by_name(lm_head, "", QuantLinear), creating a child module under
    # an empty-string name. The state_dict would then have an "lm_head..weight"
    # key (double dot) instead of "lm_head.weight", and HF's from_pretrained
    # would mark lm_head.weight as MISSING -> randomly initialized lm_head ->
    # catastrophic perplexity. Wrap at the parent level instead.
    # Quantizing lm_head (the output projection) to low bits on a small model is
    # a known quality killer (degenerate / empty generations). Gated by config so
    # it can be kept in higher precision; default preserves historical behavior.
    quantize_lm_head = bool(getattr(config, "quantize_lm_head", True))
    lm_head_orig = getattr(student_model, "lm_head", None)
    if (
        quantize_lm_head
        and isinstance(lm_head_orig, nn.Linear)
        and not isinstance(lm_head_orig, QuantLinear)
    ):
        new_lm_head = QuantLinear(
            lm_head_orig,
            wbits=config.quant.w_bits,
            group_size=config.quant.group_size,
            abits=config.quant.a_bits,
            a_group_size=config.quant.a_group_size,
            a_symmetric=config.quant.a_symmetric,
            a_dynamic=config.quant.a_dynamic,
        )
        student_model.lm_head = new_lm_head
        lm_head = new_lm_head
    else:
        if not quantize_lm_head:
            logger.info(
                "vlm_distillation.stage3: lm_head kept in full precision "
                "(quantize_lm_head=False)"
            )
        lm_head = lm_head_orig if isinstance(lm_head_orig, QuantLinear) else None

    set_quant_state(student_llm, weight_quant=True)
    if lm_head is not None:
        set_quant_state(lm_head, weight_quant=True)

    logger.info(
        "vlm_distillation.stage3: %d QuantLinear modules in the LLM "
        "(including lm_head)",
        count_quant_linears(student_llm)
        + (1 if isinstance(lm_head, QuantLinear) else 0),
    )

    # Build calibration data.
    train_samples, val_samples = get_vl_dataset(
        processor=processor,
        dataset_name=config.dataset_name,
        train_size=config.train_size,
        val_size=config.val_size,
        seed=config.seed,
    )
    train_batches = _flatten_pre_batched(train_samples)
    val_batches = _flatten_pre_batched(val_samples)
    if not train_batches:
        logger.warning("vlm_distillation.stage3: empty training set, skipping stage")
        return

    image_token_ids = _collect_image_token_ids(processor)
    if image_token_ids:
        logger.info(
            "vlm_distillation.stage3: masking %d image/vision placeholder token ids "
            "from the CE loss",
            len(image_token_ids),
        )
    pad_token_id = _resolve_pad_token_id(processor)
    supervised = sum(1 for b in train_batches if "labels" in b)
    logger.info(
        "vlm_distillation.stage3: %d/%d training samples carry supervised "
        "(assistant-only) labels; remainder fall back to full-sequence labels",
        supervised,
        len(train_batches),
    )

    # Make the LLM weights and quant params trainable; freeze everything else.
    for p in student_llm.parameters():
        p.requires_grad = True
    if lm_head is not None:
        for p in lm_head.parameters():
            p.requires_grad = True

    # Asymmetric clipping init (cheap, big stability win for 2-bit).
    if config.asymmetric_clipping.enabled:
        clip_batches = [
            _move_batch_to_device(b, device)
            for b in train_batches[: config.asymmetric_clipping.num_samples]
        ]

        def _forward(_module: nn.Module, batch: dict) -> None:
            with torch.no_grad():
                student_model(
                    **{k: v for k, v in batch.items() if k != "labels"},
                    use_cache=False,
                )

        apply_asymmetric_clipping(
            student_llm,
            clip_batches,
            config.asymmetric_clipping,
            forward_fn=_forward,
        )

    weight_params = iter_weight_params(student_llm)
    quant_params = iter_quant_params(student_llm)
    if lm_head is not None:
        weight_params = weight_params + iter_weight_params(lm_head)
        quant_params = quant_params + iter_quant_params(lm_head)

    optimiser = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": config.weight_lr},
            {"params": quant_params, "lr": config.quant_lr},
        ],
        weight_decay=config.weight_decay,
    )

    total_steps = max(
        (len(train_batches) * config.epochs) // max(config.gradient_accumulation_steps, 1),
        1,
    )
    warmup_steps = max(int(total_steps * config.warmup_ratio), 0)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(warmup_steps, 1)
        progress = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item()))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)

    afd_layer_ids: tuple[int, ...] = ()
    gamma_estimate = config.fixed_gamma if not config.use_adaptive_gamma else config.gamma_init
    gamma_running = gamma_estimate

    student_model.train()
    teacher_model.eval()

    global_step = 0
    grad_accum = max(config.gradient_accumulation_steps, 1)

    for epoch in range(config.epochs):
        optimiser.zero_grad()
        for step, batch in enumerate(train_batches):
            batch = _move_batch_to_device(batch, device)

            input_ids = batch.get("input_ids")
            if input_ids is None:
                logger.warning(
                    "vlm_distillation.stage3: batch missing input_ids, skipping step"
                )
                continue
            labels = batch.get("labels")
            if labels is None:
                labels = _make_labels(
                    input_ids,
                    image_token_ids=image_token_ids,
                    pad_token_id=pad_token_id,
                )
            else:
                # Dataset labels are HF-aligned (-100 on prompt/pad/image); the
                # losses here expect next-token-shifted labels.
                labels = _shift_dataset_labels(labels)
            batch["labels"] = labels

            want_hidden = config.distill_target == "logits+features" and config.afd_k > 0

            teacher_logits, teacher_hidden = _teacher_forward(
                teacher_model, batch, want_hidden_states=want_hidden
            )
            student_logits, student_hidden = _student_forward(
                student_model, batch, want_hidden_states=want_hidden
            )
            # Bridge across devices if teacher lives on a different GPU.
            if teacher_logits.device != student_logits.device:
                teacher_logits = teacher_logits.to(student_logits.device)
                if teacher_hidden is not None:
                    teacher_hidden = tuple(
                        h.to(student_logits.device) for h in teacher_hidden
                    )

            # Gamma update: paper averages over an initial window of steps.
            if config.use_adaptive_gamma:
                cur_gamma = teacher_confidence_gamma(teacher_logits, labels)
                if global_step < config.gamma_warmup_steps:
                    gamma_running = (gamma_running * global_step + cur_gamma) / (global_step + 1)
                gamma_estimate = gamma_running
            else:
                gamma_estimate = config.fixed_gamma

            output: DistillLossOutput = combine_distill_and_task(
                student_logits,
                teacher_logits,
                labels=labels,
                distill_weight=config.distill_weight,
                task_weight=config.task_weight,
                gamma=gamma_estimate,
                temperature=config.temperature,
                method=config.method,
            )
            loss = output.total

            if want_hidden and student_hidden is not None and teacher_hidden is not None:
                # Recompute selected layers every N steps.
                if (
                    not afd_layer_ids
                    or global_step % max(config.afd_reselect_every, 1) == 0
                ):
                    afd_layer_ids = select_distinctive_layers(
                        teacher_hidden, k=config.afd_k
                    )
                feature_loss = torch.zeros((), device=device, dtype=student_logits.dtype)
                for li in afd_layer_ids:
                    if li >= len(student_hidden):
                        continue
                    feature_loss = feature_loss + feature_mse_loss(
                        student_hidden[li], teacher_hidden[li], labels
                    )
                if afd_layer_ids:
                    feature_loss = feature_loss / len(afd_layer_ids)
                loss = loss + config.afd_weight * feature_loss

            (loss / grad_accum).backward()

            if (step + 1) % grad_accum == 0:
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(weight_params, config.grad_clip)
                optimiser.step()
                scheduler.step()
                optimiser.zero_grad()
                global_step += 1

                if global_step % max(config.log_every, 1) == 0:
                    logger.info(
                        "vlm_distillation.stage3: epoch=%d step=%d loss=%.4f "
                        "fkl=%.4f rkl=%.4f ce=%.4f gamma=%.3f lr=%.2e",
                        epoch,
                        global_step,
                        float(output.total.item()),
                        float(output.forward_kl.item()),
                        float(output.reverse_kl.item()),
                        float(output.task_ce.item()),
                        gamma_estimate,
                        scheduler.get_last_lr()[0],
                    )

        # End-of-epoch eval: average KL on the val split.
        if val_batches:
            student_model.eval()
            total_kl = 0.0
            n = 0
            with torch.no_grad():
                for batch in val_batches:
                    batch = _move_batch_to_device(batch, device)
                    if "input_ids" in batch:
                        if "labels" in batch:
                            batch["labels"] = _shift_dataset_labels(batch["labels"])
                        else:
                            batch["labels"] = _make_labels(
                                batch["input_ids"],
                                image_token_ids=image_token_ids,
                                pad_token_id=pad_token_id,
                            )
                    t_logits, _ = _teacher_forward(
                        teacher_model, batch, want_hidden_states=False
                    )
                    s_logits, _ = _student_forward(
                        student_model, batch, want_hidden_states=False
                    )
                    if t_logits.device != s_logits.device:
                        t_logits = t_logits.to(s_logits.device)
                    val_out = combine_distill_and_task(
                        s_logits,
                        t_logits,
                        labels=batch.get("labels"),
                        distill_weight=1.0,
                        task_weight=0.0,
                        gamma=gamma_estimate,
                        temperature=config.temperature,
                        method=config.method,
                    )
                    total_kl += float(val_out.total.item())
                    n += 1
            logger.info(
                "vlm_distillation.stage3: epoch=%d val_distill=%.4f",
                epoch,
                total_kl / max(n, 1),
            )
            student_model.train()

    # Fold rounded weights back into the tensors so .save_pretrained() works.
    bake_quant_into_weights(student_llm)
    if lm_head is not None:
        bake_quant_into_weights(lm_head)
    set_quant_state(student_llm, weight_quant=False)
    if lm_head is not None:
        set_quant_state(lm_head, weight_quant=False)

    logger.info("vlm_distillation.stage3: done. final gamma=%.4f", gamma_estimate)
    logger.debug("vlm_distillation.stage3 config snapshot: %s", asdict(config))
