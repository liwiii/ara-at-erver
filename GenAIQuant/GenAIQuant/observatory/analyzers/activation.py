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
import random
from typing import TYPE_CHECKING

import torch
from torch import nn
from tqdm import tqdm

from GenAIQuant.logger import logger

from ..metrics import TensorStats
from .base import BaseAnalyzer

if TYPE_CHECKING:
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils import PreTrainedTokenizer

    from GenAIQuant.model_preparer.model import Model

    from ..config import ObservatoryConfig


class ActivationAnalyzer(BaseAnalyzer):
    """Captures activations via forward hooks and computes statistics.

    Captures both input and output activations for each layer so that we
    can analyze what goes into a layer (relevant for activation quantization)
    and what comes out.
    """

    def __init__(self, config: ObservatoryConfig):
        super().__init__(config)

    def analyze(
        self,
        model: Model,
        tokenizer: PreTrainedTokenizer | None = None,
        processor: ProcessorMixin | None = None,
    ) -> tuple[list[TensorStats], list[TensorStats]]:
        """Analyze activations and return (output_stats, input_stats)."""
        logger.info("Observatory: analyzing activation distributions")

        if tokenizer is None and processor is not None:
            tokenizer = getattr(processor, "tokenizer", None)

        if tokenizer is None:
            logger.warning(
                "Observatory: no tokenizer available for activation analysis, skipping"
            )
            return [], []

        output_stats: dict[str, _RunningStats] = {}
        input_stats: dict[str, _RunningStats] = {}
        hooks: list[torch.utils.hooks.RemovableHook] = []

        for name, module in model.model.named_modules():
            if not self._should_analyze(module):
                continue
            output_stats[name] = _RunningStats(self.config.histogram_bins)
            input_stats[name] = _RunningStats(self.config.histogram_bins)
            hook = module.register_forward_hook(
                functools.partial(
                    self._capture_hook,
                    name=name,
                    output_stats=output_stats,
                    input_stats=input_stats,
                )
            )
            hooks.append(hook)

        self._run_calibration(model, tokenizer)

        for h in hooks:
            h.remove()

        out_results: list[TensorStats] = []
        in_results: list[TensorStats] = []
        for name in tqdm(
            sorted(output_stats.keys()), desc="Computing activation stats"
        ):
            rs_out = output_stats[name]
            rs_in = input_stats[name]
            if rs_out.count > 0:
                out_results.append(
                    rs_out.to_tensor_stats(name, self.config.percentiles)
                )
            if rs_in.count > 0:
                in_results.append(
                    rs_in.to_tensor_stats(f"{name}.input", self.config.percentiles)
                )

        logger.info(
            "Observatory: analyzed activations for %d layers (output + input)",
            len(out_results),
        )
        return out_results, in_results

    @staticmethod
    def _capture_hook(
        module, input, output, name: str, output_stats: dict, input_stats: dict
    ):
        # Capture output
        if isinstance(output, torch.Tensor):
            rs = output_stats.get(name)
            if rs is not None:
                rs.update(output.detach())

        # Capture input (first tensor argument)
        if (
            isinstance(input, tuple)
            and len(input) > 0
            and isinstance(input[0], torch.Tensor)
        ):
            rs = input_stats.get(name)
            if rs is not None:
                rs.update(input[0].detach())

    def _run_calibration(self, model: Model, tokenizer) -> None:
        """Run a small number of forward passes with calibration data."""
        from datasets import load_dataset

        dataset_name = self.config.activation_dataset
        seq_len = self.config.activation_seq_length
        num_samples = self.config.activation_num_samples

        logger.info(
            "Observatory: loading %d samples from %s (seq_len=%d)",
            num_samples,
            dataset_name,
            seq_len,
        )

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        texts = [row["text"] for row in ds if row["text"].strip()]  # type: ignore[index]

        raw = tokenizer("\n\n".join(texts), return_tensors="pt")
        total_tokens = raw.input_ids.shape[1]

        if total_tokens <= seq_len:
            logger.warning(
                "Observatory: dataset tokens (%d) <= seq_len (%d), using full dataset",
                total_tokens,
                seq_len,
            )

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
                    # Some models may fail on short sequences; skip silently.
                    pass


class _RunningStats:
    """Memory-efficient running statistics accumulator."""

    def __init__(self, histogram_bins: int):
        self.count: int = 0
        self.sum: float = 0.0
        self.sum_sq: float = 0.0
        self.abs_sum: float = 0.0
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")
        self.l1: float = 0.0
        self.l2_sq: float = 0.0
        self.sparse_count: int = 0
        self.total_elements: int = 0
        self.histogram_bins = histogram_bins

        # Store a reservoir sample for percentile computation
        self._reservoir: list[float] = []
        self._reservoir_max = 100_000
        self._seen: int = 0

        self._shape: list[int] = []
        self._dtype: str = ""

    def update(self, tensor: torch.Tensor) -> None:
        flat = tensor.float().flatten()
        n = flat.numel()
        self.total_elements += n

        self.sum += float(flat.sum())
        self.sum_sq += float((flat**2).sum())
        self.abs_sum += float(flat.abs().sum())
        self.min_val = min(self.min_val, float(flat.min()))
        self.max_val = max(self.max_val, float(flat.max()))
        self.l1 += float(flat.abs().sum())
        self.l2_sq += float((flat**2).sum())
        self.sparse_count += int((flat.abs() < 1e-6).sum())
        self.count += 1

        if not self._shape:
            self._shape = list(tensor.shape)
            self._dtype = str(tensor.dtype)

        # Reservoir sampling for percentiles
        if len(self._reservoir) < self._reservoir_max:
            take = min(n, self._reservoir_max - len(self._reservoir))
            indices = torch.randperm(n)[:take]
            self._reservoir.extend(flat[indices].tolist())
        else:
            # Replace with decreasing probability
            for idx in range(min(n, 1000)):
                self._seen += 1
                j = random.randint(0, self._seen)
                if j < self._reservoir_max:
                    self._reservoir[j] = float(flat[idx])

    def to_tensor_stats(self, name: str, percentiles: list[float]) -> TensorStats:
        import math

        mean = self.sum / max(self.total_elements, 1)
        variance = self.sum_sq / max(self.total_elements, 1) - mean**2
        std = math.sqrt(max(variance, 0.0))

        # Percentiles from reservoir
        pct_dict: dict[str, float] = {}
        if self._reservoir:
            sorted_res = sorted(self._reservoir)
            n = len(sorted_res)
            for p in percentiles:
                idx = min(int(p / 100.0 * n), n - 1)
                pct_dict[f"p{p:.1f}"] = sorted_res[idx]

        # Histogram from reservoir
        hist_counts: list[float] = []
        hist_edges: list[float] = []
        if self._reservoir and self.max_val > self.min_val:
            t = torch.tensor(self._reservoir)
            counts = torch.histc(
                t, bins=self.histogram_bins, min=self.min_val, max=self.max_val
            )
            hist_counts = [float(c) for c in counts]
            bw = (self.max_val - self.min_val) / self.histogram_bins
            hist_edges = [self.min_val + i * bw for i in range(self.histogram_bins + 1)]

        return TensorStats(
            name=name,
            shape=self._shape,
            dtype=self._dtype,
            num_elements=self.total_elements,
            mean=mean,
            std=std,
            min=self.min_val,
            max=self.max_val,
            abs_mean=self.abs_sum / max(self.total_elements, 1),
            l1_norm=self.l1,
            l2_norm=math.sqrt(self.l2_sq),
            sparsity=self.sparse_count / max(self.total_elements, 1),
            percentiles=pct_dict,
            histogram_counts=hist_counts,
            histogram_edges=hist_edges,
        )
