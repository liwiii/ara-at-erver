# Copyright (c) 2026 Mengzhao Chen
# Licensed under the MIT License.
# See: https://github.com/OpenGVLab/EfficientQAT/blob/main/main_e2e_qp.py
#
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

import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict

import torch
import transformers
from bitsandbytes.optim import AdamW as BnbAdamW
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import (
    barrier,
    enable_distributed,
    get_local_rank,
    init_distributed_if_needed,
    is_distributed,
    is_main_process,
)

from .checkpointing import (
    CheckpointManager,
    sanitize_checkpoint_component,
    should_checkpoint_resume,
)
from .datautils_e2e import make_data_module
from .distillation import DistillConfig, DistillationTrainer, load_teacher
from .quantizer.int_linear_fake import QuantLinear
from .utils import set_quant_state

if TYPE_CHECKING:
    from GenAIQuant.config import Config


DEFAULT_PAD_TOKEN = "[PAD]"
SEED = 0
E2E_CHECKPOINT_ENABLED = True
E2E_CHECKPOINT_RESUME = True
E2E_CHECKPOINT_ROOT_DIRNAME = "checkpoints/e2e"
E2E_CHECKPOINT_STAGE = "e2e"
E2E_CHECKPOINT_SAVE_STRATEGY = "steps"
E2E_CHECKPOINT_SAVE_STEPS = 10
E2E_CHECKPOINT_SAVE_TOTAL_LIMIT = 1


def _e2e_checkpoint_root(config, e2e_config, model) -> Path:
    """Build the canonical E2E checkpoint root for this run.

    The root is namespaced by model, dataset, and context length to avoid
    collisions across runs. It is shared by trainer checkpoints and stage metadata.
    """
    base_dir = Path(config.output_dir)
    dataset = sanitize_checkpoint_component(
        str(getattr(e2e_config, "dataset_name", "data"))
    )
    context_len = getattr(e2e_config, "pt_context_len", "na")
    model_tag = sanitize_checkpoint_component(str(getattr(model, "model_id", "model")))
    run_tag = f"{model_tag}_{dataset}_{context_len}"
    return base_dir / E2E_CHECKPOINT_ROOT_DIRNAME / run_tag


class E2ECheckpointCallback(TrainerCallback):
    def __init__(self, manager: CheckpointManager, stage: str, main_process: bool):
        """Create a thin bridge from Trainer events to stage metadata updates."""
        self.manager = manager
        self.stage = stage
        self.main_process = main_process

    def on_save(self, args, state, control, **kwargs):
        """Record each trainer save as an external checkpoint in stage history."""
        if not self.main_process or not self.manager.enabled:
            return control
        checkpoint_dir = os.path.join(
            args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        )
        if os.path.exists(checkpoint_dir):
            # Record external trainer checkpoints instead of copying payloads.
            # Trainer remains the source of truth for optimizer/model artifacts;
            # manager tracks pointers + progress metadata for orchestration.
            self.manager.record_external_checkpoint(
                stage=self.stage,
                path=Path(checkpoint_dir),
                progress={"global_step": state.global_step, "epoch": state.epoch},
            )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        """Mark the stage completed and attach the latest trainer artifact path."""
        if not self.main_process or not self.manager.enabled:
            return control
        # If no checkpoint directory exists yet (e.g., very short run with no save
        # step), `artifact_path` may be None. Stage status is still marked complete.
        latest = self.manager.get_latest_checkpoint_path(self.stage)
        self.manager.mark_stage_completed(
            stage=self.stage,
            artifact_path=latest,
            progress={"global_step": state.global_step, "epoch": state.epoch},
        )
        return control


def _make_inputs_require_grad(module, input, output):
    output.requires_grad_(True)


def e2e_qp(model, tokenizer, config: Config):
    """Performs end-to-end (E2E) quantization-aware training after
    blockwise quantization.

    This function fine-tunes the quantization scales of a pre-quantized model using
    a small calibration dataset. It freezes all model parameters except the
    quantization scale parameters, then optimizes those scales to minimize
    task loss (e.g., language modeling loss) on the calibration data.

    Args:
        model:
        tokenizer: A Hugging Face tokenizer for the model.
        config: Configuration object containing E2E quantization settings.

    Returns:
        The same model object with optimized quantization scales.
    """
    enable_distributed()
    init_distributed_if_needed()
    distributed = is_distributed()
    local_rank = get_local_rank()
    main_process = (not distributed) or is_main_process()

    qat_config = config.quantization.qat

    ################### FIXME ###################
    ## This `SimpleNamespace` object should not need to be create
    ## e2econfig should be a pydantic.BaseModel object not a simple dict
    e2e_config = SimpleNamespace(**qat_config.e2e)
    #############################################

    # Keep E2E-specific defaults local to the E2E stage. This avoids changing
    # empty `qat.e2e: {}` payloads at config normalization time.
    if not hasattr(e2e_config, "w_bits"):
        e2e_config.w_bits = qat_config.w_bits

    target_dtype = qat_config.target_dtype
    if not isinstance(target_dtype, torch.dtype):
        raise RuntimeError("Target dtype could not be resolved for Efficient QAT E2E.")
    e2e_config.bf16 = target_dtype == torch.bfloat16
    logger.info("Using target dtype %s for E2E", target_dtype)

    if config.device == "cpu":
        model.cpu()
    else:
        model.gpu()

    if distributed and torch.cuda.is_available():
        # Each process uses its local GPU for E2E scale optimization.
        torch.cuda.set_device(local_rank)
        model.model.to(dtype=target_dtype, device=f"cuda:{local_rank}")
    else:
        model.model.to(dtype=target_dtype)

    default_context_len = int(getattr(qat_config, "training_seqlen", 2048) or 2048)
    tokenizer.model_max_length = getattr(
        e2e_config, "pt_context_len", default_context_len
    )

    if not distributed:
        setattr(model.model, "model_parallel", True)
        setattr(model.model, "is_parallelizable", True)

    ################### WARNING ###################
    ## This could be problematic. We should not be changing the
    ## original model config, without any backups / logic to
    ## rever to the original state
    model.model.config.torch_dtype = target_dtype
    ################### WARNING ###################

    model.model.train()

    if tokenizer.pad_token is None:
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict={"pad_token": DEFAULT_PAD_TOKEN},
            tokenizer=tokenizer,
            model=model.model,
        )

    special_tokens = {}
    eos_token = _resolve_token_string(
        tokenizer=tokenizer, token_id=model.model.config.eos_token_id
    )
    if eos_token is not None:
        special_tokens["eos_token"] = eos_token

    bos_token = _resolve_token_string(
        tokenizer=tokenizer, token_id=model.model.config.bos_token_id
    )
    if bos_token is not None:
        special_tokens["bos_token"] = bos_token

    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)

    for _, param in model.model.named_parameters():
        # freeze base model's layers
        param.requires_grad = False

    if getattr(e2e_config, "gradient_checkpointing", False):
        model.model._requires_grads_hook = (
            model.model.get_input_embeddings().register_forward_hook(
                _make_inputs_require_grad
            )
        )
        model.model.gradient_checkpointing_enable()

    if e2e_config.bf16:
        for name, module in model.model.named_modules():
            if "norm" in name or "lm_head" in name or "embed_tokens" in name:
                if hasattr(module, "weight") and module.weight.dtype != target_dtype:
                    module.to(target_dtype)

    model.model.config.use_cache = False  # disable caching for training

    # Block_AP ends by quantizing weights in-place and disabling QuantLinear's
    # fake-quant path.For E2E scale optimization, re-enable weight fake quantization
    # so scale parameters participate in the forward pass (otherwise their grads are
    # None and fp16 GradScaler asserts in optimizer.step()).

    set_quant_state(model.model, weight_quant=True)

    # Keep trainable quantization parameters in FP32 so AMP GradScaler can
    # unscale safely.(GradScaler will raise if it encounters FP16 gradients
    # in the optimizer parameters.)
    for module in model.model.modules():
        if not isinstance(module, QuantLinear):
            continue
        quantizer = (
            module.weight_quantizer if hasattr(module, "weight_quantizer") else None
        )
        if quantizer is None:
            continue
        quantizer.scale = torch.nn.Parameter(
            quantizer.scale.detach().float(),
            requires_grad=quantizer.scale.requires_grad,
        )
        quantizer.zero_point = torch.nn.Parameter(
            quantizer.zero_point.detach().float(),
            requires_grad=False,
        )
    logger.info("Blockwise Quantized model loaded")
    seed = e2e_config.seed if hasattr(e2e_config, "seed") else SEED
    set_seed(seed)
    data_module = make_data_module(tokenizer=tokenizer, e2e_config=e2e_config)

    checkpoint_root = None
    checkpoint_manager = None
    resume_from_checkpoint = None
    if E2E_CHECKPOINT_ENABLED:
        # `checkpoint_root` is the canonical location used by both:
        # 1) HF Trainer output directories, and
        # 2) GenAIQuant stage metadata/manifests.
        checkpoint_root = _e2e_checkpoint_root(config, e2e_config, model)
        checkpoint_manager = CheckpointManager(
            root=checkpoint_root,
            algorithm=E2E_CHECKPOINT_STAGE,
            config=config,
            enabled=True,
            resume=E2E_CHECKPOINT_RESUME,
        )
        if should_checkpoint_resume(checkpoint_manager, E2E_CHECKPOINT_STAGE):
            # Resume picks up the latest trainer checkpoint if present.
            # Trainer handles optimizer/scheduler RNG restoration internally.
            latest = checkpoint_manager.get_latest_checkpoint_path(E2E_CHECKPOINT_STAGE)
            if latest is not None:
                # Pass explicit path to `trainer.train(...)` to avoid any ambiguity
                # with HF auto-discovery when multiple folders exist.
                resume_from_checkpoint = str(latest)
                logger.info("Resuming E2E from checkpoint %s", resume_from_checkpoint)
        if main_process:
            # Stage starts at step/epoch 0; callback updates are written as trainer saves.
            # If resume is active, callback updates will overwrite this with resumed
            # progress on the first save/end event.
            checkpoint_manager.mark_stage_in_progress(
                E2E_CHECKPOINT_STAGE, progress={"global_step": 0, "epoch": 0}
            )

    scale_params: list[torch.nn.Parameter] = []
    for name, module in model.model.named_modules():
        if isinstance(module, QuantLinear) and "head" not in name:
            scale_param = (
                module.weight_quantizer.scale
                if hasattr(module.weight_quantizer, "scale")
                else None
            )
            if isinstance(scale_param, torch.nn.Parameter):
                scale_param.requires_grad = True
                scale_params.append(scale_param)
    if not scale_params:
        logger.warning("No QuantLinear scale parameters found for E2E optimization.")
    optimizer_grouped_parameters = [
        {
            "params": scale_params,
            "weight_decay": 0.0,
            "lr": e2e_config.learning_rate,
        }
    ]
    optimizer = BnbAdamW(optimizer_grouped_parameters)

    use_cuda = torch.cuda.is_available() and config.device != "cpu"
    enable_fp16 = use_cuda and target_dtype == torch.float16
    enable_bf16 = use_cuda and target_dtype == torch.bfloat16

    per_device_train_batch_size = (
        e2e_config.per_device_train_batch_size
        if hasattr(e2e_config, "per_device_train_batch_size")
        else 1
    )
    grad_acc_steps = (
        e2e_config.gradient_accumulation_steps
        if hasattr(e2e_config, "gradient_accumulation_steps")
        else 16
    )
    max_grad_norm = (
        e2e_config.max_grad_norm if hasattr(e2e_config, "max_grad_norm") else 0.3
    )
    lr_scheduler_type = (
        e2e_config.lr_scheduler_type
        if hasattr(e2e_config, "lr_scheduler_type")
        else "cosine"
    )
    warmup_ratio = (
        e2e_config.warmup_ratio if hasattr(e2e_config, "warmup_ratio") else 0.03
    )
    logging_steps = (
        e2e_config.logging_steps if hasattr(e2e_config, "logging_steps") else 10
    )
    predict_with_generate = (
        e2e_config.predict_with_generate
        if hasattr(e2e_config, "predict_with_generate")
        else False
    )

    training_args = Seq2SeqTrainingArguments(
        # Route Trainer artifacts into the stage root when checkpointing is enabled.
        # This keeps stage metadata and trainer folders colocated.
        output_dir=str(checkpoint_root / "trainer")
        if checkpoint_root is not None
        else str(config.output_dir),
        learning_rate=e2e_config.learning_rate,
        weight_decay=0.0,
        per_device_train_batch_size=per_device_train_batch_size,
        predict_with_generate=predict_with_generate,
        remove_unused_columns=False,
        optim="paged_adamw_32bit",
        gradient_accumulation_steps=grad_acc_steps,
        max_grad_norm=max_grad_norm,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        fp16=enable_fp16,
        bf16=enable_bf16,
        # Keep trainer save cadence aligned with our E2E checkpoint policy.
        save_strategy=E2E_CHECKPOINT_SAVE_STRATEGY,
        save_steps=E2E_CHECKPOINT_SAVE_STEPS,
        save_total_limit=E2E_CHECKPOINT_SAVE_TOTAL_LIMIT,
    )
    distill_config = DistillConfig.from_mapping(getattr(e2e_config, "distill", None))
    teacher = None
    if distill_config.enabled:
        teacher = load_teacher(
            distill_config.teacher_model_id or model.model_id,
            dtype=distill_config.teacher_dtype or target_dtype,
            device=distill_config.teacher_device or config.device,
        )

    # Step 8: Initialize Hugging Face trainer
    trainer = DistillationTrainer(
        model=model.model,
        tokenizer=tokenizer,
        args=training_args,
        optimizers=(optimizer, None),
        teacher=teacher,
        distill_config=distill_config,
        **{
            k: v for k, v in data_module.items() if k != "predict_dataset"
        },  # exclude test dataset
    )
    if checkpoint_manager is not None:
        # Callback bridges trainer-native checkpoint events to CheckpointManager.
        # We avoid custom save logic in the training loop itself to keep Trainer
        # behavior standard and let callbacks observe native save boundaries.
        trainer.add_callback(
            E2ECheckpointCallback(
                checkpoint_manager, E2E_CHECKPOINT_STAGE, main_process
            )
        )

    print_trainable_parameters(e2e_config, model.model)
    logger.info("*** Train ***")
    if resume_from_checkpoint:
        # Explicit path avoids trainer auto-discovery ambiguity in mixed runs.
        # Resume semantics for model/optimizer/scheduler/RNG are delegated to HF.
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        train_result = trainer.train()
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # final clean-up and save
    torch.cuda.empty_cache()
    model.model.to(target_dtype)
    if qat_config.save_quant_dir and main_process:
        logger.info("Saving model after E2E")
        model_path = config.output_dir / f"{model.model_id}_e2e"
        model.model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)
    barrier()

    return model


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size
    not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings_data = model.get_input_embeddings().weight.data
        output_embeddings_data = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings_data[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )
        output_embeddings_avg = output_embeddings_data[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )

        input_embeddings_data[-num_new_tokens:] = input_embeddings_avg
        output_embeddings_data[-num_new_tokens:] = output_embeddings_avg


def _resolve_token_string(tokenizer: transformers.PreTrainedTokenizer, token_id):
    """Return a valid token string for tokenizer.add_special_tokens."""
    if token_id is None:
        return None
    if isinstance(token_id, (list, tuple)):
        if len(token_id) == 0:
            return None
        token_id = token_id[0]
    token = tokenizer.convert_ids_to_tokens(token_id)
    if isinstance(token, list):
        return token[0] if token else None
    return token


def print_trainable_parameters(args, model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for name, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print("*" * 80)
    if args.w_bits == 4:
        trainable_params /= 2
    logger.info(
        f"trainable params: {trainable_params} || "
        f"all params: {all_param} || "
        f"trainable: {100 * trainable_params / all_param}"
    )
