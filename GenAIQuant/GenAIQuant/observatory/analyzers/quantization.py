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

import functools
import math
import random
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from GenAIQuant.evaluation.qdq import qdq_group
from GenAIQuant.logger import logger

from ..metrics import QuantizationError
from .base import BaseAnalyzer

if TYPE_CHECKING:
    from transformers.tokenization_utils import PreTrainedTokenizer

    from GenAIQuant.config.config import QConfig
    from GenAIQuant.model_preparer.model import Model

    from ..config import ObservatoryConfig


class QuantizationAnalyzer(BaseAnalyzer):
    """Simulates quantization via QDQ and measures error per layer.

    Analyzes both weight quantization error (per-layer QDQ on weights) and
    activation quantization error (per-layer QDQ on activation outputs using
    calibration data).
    """

    def __init__(self, config: ObservatoryConfig):
        super().__init__(config)

    def analyze(
        self,
        model: Model,
        w_qconfig: QConfig,
        a_qconfig: QConfig | None = None,
        tokenizer: "PreTrainedTokenizer | None" = None,
    ) -> list[QuantizationError]:
        logger.info("Observatory: analyzing quantization error")

        vision_name = model.meta.vision_model_name
        errors: list[QuantizationError] = []

        # --- Weight QDQ error ---
        weight_modules = [
            (name, mod)
            for name, mod in model.model.named_modules()
            if self._should_analyze(mod)
            and hasattr(mod, "weight")
            and mod.weight is not None
        ]

        for name, module in tqdm(weight_modules, desc="Weight quantization analysis"):
            is_vision = vision_name is not None and vision_name in name
            qcfg = w_qconfig.vision if is_vision else w_qconfig.language

            w = module.weight.data
            w_qdq = qdq_group(
                w,
                n_bits=qcfg.n_bits,
                group_size=qcfg.group_size,
                offset_enabled=qcfg.offset_enabled,
                is_two_power=qcfg.is_two_power,
            )

            errors.append(self._compute_error(name, w, w_qdq, qcfg, target="weight"))

        logger.info(
            "Observatory: analyzed weight quantization for %d layers", len(errors)
        )

        # --- Activation QDQ error ---
        if a_qconfig is not None and tokenizer is not None:
            act_errors = self._analyze_activation_qdq(
                model, a_qconfig, tokenizer, vision_name
            )
            errors.extend(act_errors)
            logger.info(
                "Observatory: analyzed activation quantization for %d layers",
                len(act_errors),
            )

        return errors

    def _analyze_activation_qdq(
        self,
        model: Model,
        a_qconfig: QConfig,
        tokenizer,
        vision_name: str | None,
    ) -> list[QuantizationError]:
        """Run calibration data, capture outputs, apply QDQ, measure error."""
        from datasets import load_dataset

        logger.info("Observatory: analyzing activation quantization error")

        # Collect per-layer activation tensors (one sample at a time to save memory)

        modules_to_analyze = {
            name: mod
            for name, mod in model.model.named_modules()
            if self._should_analyze(mod)
        }

        # We accumulate error stats across samples using running accumulators
        accumulators: dict[str, _ErrorAccumulator] = {
            name: _ErrorAccumulator() for name in modules_to_analyze
        }

        hooks: list[torch.utils.hooks.RemovableHook] = []

        def _qdq_error_hook(module, input, output, name: str):
            if not isinstance(output, torch.Tensor):
                return
            is_vision = vision_name is not None and vision_name in name
            qcfg = a_qconfig.vision if is_vision else a_qconfig.language
            out_qdq = qdq_group(
                output,
                n_bits=qcfg.n_bits,
                group_size=qcfg.group_size,
                offset_enabled=qcfg.offset_enabled,
                is_two_power=qcfg.is_two_power,
            )
            accumulators[name].update(output.detach(), out_qdq.detach())

        for name, mod in modules_to_analyze.items():
            hook = mod.register_forward_hook(
                functools.partial(_qdq_error_hook, name=name)
            )
            hooks.append(hook)

        # Run calibration
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        texts = [row["text"] for row in ds if row["text"].strip()]  # type: ignore[index]
        raw = tokenizer("\n\n".join(texts), return_tensors="pt")
        total_tokens = raw.input_ids.shape[1]
        seq_len = self.config.activation_seq_length
        num_samples = self.config.activation_num_samples
        device = next(model.model.parameters()).device

        model.model.eval()
        rng = random.Random(42)
        with torch.no_grad():
            for _ in range(num_samples):
                start = rng.randint(0, max(0, total_tokens - seq_len - 1))
                input_ids = raw.input_ids[:, start : start + seq_len].to(device)
                try:
                    model.model(input_ids)
                except Exception:
                    pass

        for h in hooks:
            h.remove()

        # Build final error results
        results: list[QuantizationError] = []
        for name in sorted(accumulators.keys()):
            acc = accumulators[name]
            if acc.count == 0:
                continue
            is_vision = vision_name is not None and vision_name in name
            qcfg = a_qconfig.vision if is_vision else a_qconfig.language
            results.append(acc.to_quant_error(name, qcfg))

        return results

    def _compute_error(
        self,
        name: str,
        original: torch.Tensor,
        quantized: torch.Tensor,
        qcfg,
        target: str = "weight",
    ) -> QuantizationError:
        orig_f = original.float()
        quant_f = quantized.float()
        diff = orig_f - quant_f

        mse = float((diff**2).mean())
        mae = float(diff.abs().mean())
        signal_power = float((orig_f**2).mean())
        snr_db = 10.0 * math.log10(signal_power / max(mse, 1e-30))

        cos_sim = float(
            F.cosine_similarity(
                orig_f.flatten().unsqueeze(0), quant_f.flatten().unsqueeze(0)
            )
        )

        kl_div = self.compute_kl_divergence(
            original, quantized, n_bins=self.config.histogram_bins
        )
        err_conc = self.compute_error_concentration(original, quantized)

        return QuantizationError(
            name=name,
            n_bits=qcfg.n_bits,
            group_size=qcfg.group_size,
            target=target,
            mse=mse,
            rmse=math.sqrt(mse),
            mae=mae,
            snr_db=snr_db,
            cosine_similarity=cos_sim,
            max_abs_error=float(diff.abs().max()),
            sparsity_original=float((orig_f.abs() < 1e-6).float().mean()),
            sparsity_quantized=float((quant_f.abs() < 1e-6).float().mean()),
            kl_divergence=kl_div,
            error_concentration_top1pct=err_conc,
        )


class _ErrorAccumulator:
    """Accumulates quantization error statistics across multiple samples."""

    def __init__(self):
        self.count: int = 0
        self.total_elements: int = 0
        self.sum_sq_err: float = 0.0
        self.sum_abs_err: float = 0.0
        self.sum_signal_power: float = 0.0
        self.max_abs_err: float = 0.0
        self.cos_sim_sum: float = 0.0
        self.sparse_orig: int = 0
        self.sparse_quant: int = 0
        # For KL: keep reservoir of (original, quantized) sample pairs
        self._orig_reservoir: list[float] = []
        self._quant_reservoir: list[float] = []
        self._reservoir_max = 50_000
        self._seen: int = 0
        # Error concentration: keep top-k squared errors
        self._sq_err_topk: list[float] = []
        self._total_sq_err: float = 0.0

    def update(self, original: torch.Tensor, quantized: torch.Tensor) -> None:
        orig_f = original.float().flatten()
        quant_f = quantized.float().flatten()
        diff = orig_f - quant_f
        n = orig_f.numel()

        self.count += 1
        self.total_elements += n
        self.sum_sq_err += float((diff**2).sum())
        self.sum_abs_err += float(diff.abs().sum())
        self.sum_signal_power += float((orig_f**2).sum())
        self.max_abs_err = max(self.max_abs_err, float(diff.abs().max()))
        self.cos_sim_sum += float(
            F.cosine_similarity(orig_f.unsqueeze(0), quant_f.unsqueeze(0))
        )
        self.sparse_orig += int((orig_f.abs() < 1e-6).sum())
        self.sparse_quant += int((quant_f.abs() < 1e-6).sum())

        # Reservoir sampling for KL
        if len(self._orig_reservoir) < self._reservoir_max:
            take = min(n, self._reservoir_max - len(self._orig_reservoir))
            indices = torch.randperm(n)[:take]
            self._orig_reservoir.extend(orig_f[indices].tolist())
            self._quant_reservoir.extend(quant_f[indices].tolist())

        # Error concentration
        sq_err = diff**2
        self._total_sq_err += float(sq_err.sum())
        k = max(1, int(n * 0.01))
        topk_vals = sq_err.topk(k).values.tolist()
        self._sq_err_topk.extend(topk_vals)
        # Keep only top entries to bound memory
        if len(self._sq_err_topk) > self._reservoir_max:
            self._sq_err_topk.sort(reverse=True)
            self._sq_err_topk = self._sq_err_topk[: self._reservoir_max // 2]

    def to_quant_error(self, name: str, qcfg) -> QuantizationError:
        mse = self.sum_sq_err / max(self.total_elements, 1)
        mae = self.sum_abs_err / max(self.total_elements, 1)
        signal_power = self.sum_signal_power / max(self.total_elements, 1)
        snr_db = 10.0 * math.log10(signal_power / max(mse, 1e-30))
        cos_sim = self.cos_sim_sum / max(self.count, 1)

        # KL from reservoirs
        kl_div = 0.0
        if self._orig_reservoir and self._quant_reservoir:
            kl_div = BaseAnalyzer.compute_kl_divergence(
                torch.tensor(self._orig_reservoir),
                torch.tensor(self._quant_reservoir),
            )

        # Error concentration
        err_conc = 0.0
        if self._total_sq_err > 1e-30 and self._sq_err_topk:
            k_target = max(1, int(self.total_elements * 0.01))
            self._sq_err_topk.sort(reverse=True)
            top_sum = sum(self._sq_err_topk[:k_target])
            err_conc = top_sum / self._total_sq_err

        return QuantizationError(
            name=name,
            n_bits=qcfg.n_bits,
            group_size=qcfg.group_size,
            target="activation",
            mse=mse,
            rmse=math.sqrt(mse),
            mae=mae,
            snr_db=snr_db,
            cosine_similarity=cos_sim,
            max_abs_error=self.max_abs_err,
            sparsity_original=self.sparse_orig / max(self.total_elements, 1),
            sparsity_quantized=self.sparse_quant / max(self.total_elements, 1),
            kl_divergence=kl_div,
            error_concentration_top1pct=err_conc,
        )
