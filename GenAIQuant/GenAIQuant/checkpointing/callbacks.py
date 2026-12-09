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

from collections.abc import Callable
from typing import Any

from transformers import TrainerCallback

from GenAIQuant.checkpointing.manager import StageStatus
from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import is_main_process


class PayloadCheckpointCallback(TrainerCallback):
    def __init__(
        self,
        manager,
        payload_builder: Callable[..., dict[str, Any]],
        payload_loader: Callable[..., None] | None = None,
        stage: str = "train",
        save_every_n_steps: int = 500,
        logger_prefix: str = "Checkpoint",
    ):
        self.manager = manager
        self.payload_builder = payload_builder
        self.payload_loader = payload_loader
        self.stage = stage
        self.save_every = save_every_n_steps
        self.logger_prefix = logger_prefix

    def _build_payload(
        self,
        *,
        model,
        optimizer,
        lr_scheduler,
        state,
    ) -> dict[str, Any]:
        return self.payload_builder(
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            state=state,
            step=state.global_step,
        )

    def on_train_begin(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        ckpt = self.manager.load_latest_checkpoint(self.stage)

        if not ckpt:
            logger.info(
                "No %s checkpoint found. Starting fresh training.", self.logger_prefix
            )
            return

        if self.payload_loader is None:
            logger.info(
                "%s checkpoint found, but no payload loader was configured.",
                self.logger_prefix,
            )
            return

        self.payload_loader(
            checkpoint=ckpt,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            state=state,
            args=args,
        )

    def on_step_end(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        if state.global_step == 0 or state.global_step % self.save_every != 0:
            return

        self.manager.save_checkpoint(
            stage=self.stage,
            filename=f"ckpt_step_{state.global_step}.pt",
            payload=self._build_payload(
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                state=state,
            ),
            progress={"step": state.global_step},
        )

        logger.info(
            "Saved %s checkpoint at step %d", self.logger_prefix, state.global_step
        )

    def on_train_end(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        self.manager.save_checkpoint(
            stage=self.stage,
            filename="ckpt_final.pt",
            payload=self._build_payload(
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                state=state,
            ),
            progress={"step": state.global_step},
            status=StageStatus.COMPLETED,
        )

        logger.info("%s training complete. Final checkpoint saved.", self.logger_prefix)


class FullCheckpointCallback(TrainerCallback):
    def __init__(self, manager, save_every_n_steps=500):
        self.manager = manager
        self.save_every = save_every_n_steps

    def on_train_begin(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        ckpt = self.manager.load_latest_checkpoint("train")

        if not ckpt:
            logger.info("No checkpoint found. Starting fresh training.")
            return

        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["scheduler"])

        state.global_step = self.manager.state["stages"]["train"].progress["step"]
        logger.info(f"Resumed training from step {state.global_step}")

    def on_step_end(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        if not is_main_process():
            return

        if state.global_step % self.save_every != 0:
            return

        self.manager.save_checkpoint(
            stage="train",
            filename=f"ckpt_step_{state.global_step}.pt",
            payload={
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": lr_scheduler.state_dict(),
            },
            progress={"step": state.global_step},
        )

        logger.info(f"Saved checkpoint at step {state.global_step}")

    def on_train_end(
        self,
        args,
        state,
        control,
        model=None,
        optimizer=None,
        lr_scheduler=None,
        **kwargs,
    ):
        if not is_main_process():
            return

        self.manager.save_checkpoint(
            stage="train",
            filename="ckpt_final.pt",
            payload={
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": lr_scheduler.state_dict(),
            },
            progress={"step": state.global_step},
            status=StageStatus.COMPLETED,
        )

        logger.info("Training complete. Final checkpoint saved.")
