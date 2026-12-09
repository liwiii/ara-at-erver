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

from typing import Any, Optional

import torch
from torch import nn
from transformers import Seq2SeqTrainer

from GenAIQuant.logger import logger

from .afd import AFDSelection, afd_feature_loss, select_afd_layers
from .config import DistillConfig
from .eakld import eakld_loss


class DistillationTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer with optional EAKLD + AFD distillation.

    Args (in addition to the parent class):
        teacher: Frozen ``nn.Module`` to use as the FP teacher. Must
            share architecture with the student (same number of decoder
            layers, same hidden dim) for AFD to work. Pass ``None`` only
            when ``distill_config.enabled`` is False -> we'll raise
            otherwise.
        distill_config: :class:`DistillConfig`. ``enabled=False`` makes
            this trainer behave identically to ``Seq2SeqTrainer``.
    """

    def __init__(
        self,
        *args: Any,
        teacher: Optional[nn.Module] = None,
        distill_config: Optional[DistillConfig] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.distill_config = distill_config or DistillConfig()
        self.distill_config.validate()

        if self.distill_config.enabled and teacher is None:
            raise ValueError(
                "DistillationTrainer: distill_config.enabled=True but no "
                "teacher was provided."
            )

        object.__setattr__(self, "_teacher", teacher)

        self._afd_cache: Optional[AFDSelection] = None
        self._afd_cache_step: int = -1

    @property
    def teacher(self) -> Optional[nn.Module]:
        return getattr(self, "_teacher", None)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    def compute_loss(  # type: ignore[override]
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ):
        if not self.distill_config.enabled:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        labels = inputs.get("labels")
        need_feature = self.distill_config.alpha_feature > 0.0

        student_outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            labels=labels,
            output_hidden_states=need_feature,
            use_cache=False,
            return_dict=True,
        )

        task_loss = student_outputs.loss
        if task_loss is None:

            raise RuntimeError(
                "DistillationTrainer: student returned no `.loss`; this "
                "trainer expects `labels` in the inputs (causal-LM)."
            )


        want_logits = self.distill_config.alpha_logit > 0.0
        want_feature = need_feature
        with torch.no_grad():
            teacher_outputs = self.teacher(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                output_hidden_states=want_feature,
                use_cache=False,
                return_dict=True,
            )

        # ---- EAKLD logit distillation --------------------------------
        if want_logits:
            eakld_out = eakld_loss(
                student_logits=student_outputs.logits,
                teacher_logits=teacher_outputs.logits.to(student_outputs.logits.device),
                labels=labels,
                k=self.distill_config.eakld_k,
                temperature=self.distill_config.eakld_temperature,
                return_components=self.distill_config.log_components,
            )
            if self.distill_config.log_components:
                logit_loss = eakld_out.loss  # type: ignore[union-attr]
            else:
                logit_loss = eakld_out  # type: ignore[assignment]
        else:
            logit_loss = task_loss.new_zeros(())
            eakld_out = None

        # ---- AFD feature distillation --------------------------------
        if want_feature:
            selection = self._maybe_select_afd_layers(
                teacher_hidden_states=teacher_outputs.hidden_states,
                labels=labels,
            )
            # Move teacher hidden states to the student device only on
            # the layers we actually need -> keeps cross-device traffic
            # to ``afd_k`` tensors instead of ``L + 1``.
            student_device = student_outputs.hidden_states[0].device
            t_hs = teacher_outputs.hidden_states
            picked_teacher = list(t_hs)
            for l in selection.layer_indices:
                if picked_teacher[l].device != student_device:
                    picked_teacher[l] = picked_teacher[l].to(student_device)
            feature_loss = afd_feature_loss(
                student_hidden_states=student_outputs.hidden_states,
                teacher_hidden_states=picked_teacher,
                layer_indices=selection.layer_indices,
                labels=labels,
            )
        else:
            selection = None
            feature_loss = task_loss.new_zeros(())

        # ---- Combine -------------------------------------------------
        cfg = self.distill_config

        total = (
            cfg.alpha_task * task_loss
            + cfg.alpha_logit * logit_loss.to(task_loss.dtype)
            + cfg.alpha_feature * feature_loss.to(task_loss.dtype)
        )

        # ---- Logging --------------------------------------------------
        if cfg.log_components:
            self._maybe_log_components(
                task_loss=task_loss,
                eakld_out=eakld_out,
                feature_loss=feature_loss,
                selection=selection,
            )

        if return_outputs:
            return total, student_outputs
        return total

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _maybe_select_afd_layers(
        self,
        teacher_hidden_states: tuple[torch.Tensor, ...],
        labels: Optional[torch.Tensor],
    ) -> AFDSelection:
        """Reselect every ``afd_reselect_every`` steps; cache otherwise.

        ``self.state.global_step`` is the canonical HF step counter; it
        ticks per optimizer step, not per micro-batch, which matches the
        cadence we want for "occasionally reselect".
        """
        cur_step = int(getattr(self.state, "global_step", 0))
        every = self.distill_config.afd_reselect_every
        stale = (
            self._afd_cache is None
            or (cur_step - self._afd_cache_step) >= every
            or cur_step == 0
        )
        if stale:
            self._afd_cache = select_afd_layers(
                teacher_hidden_states=teacher_hidden_states,
                k=self.distill_config.afd_k,
                labels=labels,
            )
            self._afd_cache_step = cur_step
        return self._afd_cache  # type: ignore[return-value]

    def _maybe_log_components(
        self,
        *,
        task_loss: torch.Tensor,
        eakld_out,
        feature_loss: torch.Tensor,
        selection: Optional[AFDSelection],
    ) -> None:
        """Emit per-component diagnostics on logging steps only.

        We piggyback on the trainer's existing logging cadence
        (``args.logging_steps``) -> this keeps log volume sane and avoids
        a per-step .item() sync on hot training loops.
        """
        if not hasattr(self, "state") or self.state is None:
            return
        log_steps = max(1, int(getattr(self.args, "logging_steps", 1)))
        if self.state.global_step == 0 or self.state.global_step % log_steps != 0:
            return

        with torch.no_grad():
            extras = {
                "task_loss": float(task_loss.detach().item()),
                "feature_loss": float(feature_loss.detach().item()),
            }
            if eakld_out is not None and hasattr(eakld_out, "lam"):
                extras.update(
                    {
                        "eakld_lambda": float(eakld_out.lam.item()),
                        "eakld_fkl": float(eakld_out.forward_kl.item()),
                        "eakld_rkl": float(eakld_out.reverse_kl.item()),
                    }
                )
            if selection is not None:
                extras["afd_layers"] = list(selection.layer_indices)
        logger.info("Distill step=%d %s", self.state.global_step, extras)
