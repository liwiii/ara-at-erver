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

import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from tqdm import tqdm
from transformers.modeling_utils import PreTrainedModel

from GenAIQuant.logger import logger
from GenAIQuant.model_preparer.utils import ModelType
from GenAIQuant.utils import load_custom_dataset, recursive_map_to_device
from GenAIQuant.utils.dataset_utils import DatasetProvider
from GenAIQuant.utils.distributed import (
    all_reduce,
    enable_distributed,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed_if_needed,
    is_distributed,
)
from GenAIQuant.utils.vlm_calib import (
    build_vlm_calib_dataset,
    resolve_vlm_calibration_dataset,
)

from ...utils.quantizers import Quantizer
from ..base import Ptq
from .base_quantization import GPTQ_Quantizer

if TYPE_CHECKING:
    from GenAIQuant.config.config import Config, QConfigOptions
    from GenAIQuant.interfaces import ModuleInterface
    from GenAIQuant.model_preparer.model import Model


GPTQConfig: dict[str, Any] = {
    "seqlen": 128,
    "split": {"wikitext": "train", "c4": "train"},
    "act_order": True,
    "static_groups": True,
    "percdamp": 0.01,
    "default_bit_width": 4,
}


class CatcherException(BaseException):
    def __init__(self):
        pass


def _shard_indices(total: int, world_size: int, rank: int) -> tuple[int, int]:
    # Split work across ranks for multi-GPU calibration/quantization.
    if world_size <= 1 or total <= 0:
        return 0, total
    if total < world_size:
        if rank < total:
            return rank, rank + 1
        return 0, 0
    base = total // world_size
    remainder = total % world_size
    start = rank * base + min(rank, remainder)
    end = start + base + (1 if rank < remainder else 0)
    return start, min(end, total)


def _sync_quantizer_stats(
    quantizer: GPTQ_Quantizer, *, sync_across_ranks: bool
) -> None:
    if not sync_across_ranks or not is_distributed():
        return
    if quantizer.H is None:
        return
    # Aggregate Hessian stats across ranks to keep quantizer state consistent.
    nsamples = torch.tensor(
        quantizer.nsamples, device=quantizer.H.device, dtype=quantizer.H.dtype
    )
    weighted = all_reduce(quantizer.H * nsamples)
    total = all_reduce(nsamples)
    total_value = total.item()
    if total_value <= 0:
        return
    quantizer.H = weighted / total
    quantizer.H = (quantizer.H + quantizer.H.transpose(-1, -2)) * 0.5
    quantizer.nsamples = int(total_value)


def _extract_qwen_vl_encoder_inputs(
    model: Model,
    num_samples: int,
    dataloader,
    device: str = "cpu",
):
    inputs = []
    input_kwargs = {}

    model.gpu()

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.wrapped_module: nn.Module = module

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("wrapped_module"), name)

        def forward(self, hidden_states, **kwargs):
            # assumes only 1 input
            # ensures input is on CPU to conserve VRAM
            inputs.append(hidden_states.cpu())

            # input_kwargs["attention_mask"] = attention_mask
            for key in kwargs:
                if isinstance(kwargs[key], torch.Tensor):
                    input_kwargs[key] = kwargs[key].cpu()
                else:
                    input_kwargs[key] = kwargs[key]

            raise CatcherException

    assert model.vision_layers is not None
    # assert layers is not None
    layers = model.vision_layers

    wrapped_layer = Catcher(layers[0])
    layers[0] = wrapped_layer

    with torch.no_grad():
        for batch in dataloader:
            try:
                batch = batch.to(device)
                model.model(**batch)
            except CatcherException:
                # if this exception hits, the Catcher has captured the
                # required values into `input_kwargs`
                pass

    if device != "cpu":
        torch.cuda.empty_cache()

    layers[0] = wrapped_layer.wrapped_module

    model.cpu()
    # for x in inputs:
    #     print(x.shape)
    return torch.cat([x.unsqueeze(0) for x in inputs], dim=0), input_kwargs


def _extract_llama_decoder_inputs(
    model: Model,
    num_samples: int,
    seq_len: int,
    dataloader: list[tuple[torch.Tensor, ...]],
    device: str = "cpu",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dtype = next(iter(model.model.parameters())).dtype

    inputs = torch.zeros(
        (num_samples, seq_len, model.model_config.hidden_size),
        dtype=dtype,
        device=device,
    )

    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.wrapped_module: nn.Module = module

        def __getattr__(self, name):
            # Transparent stand-in: delegate any attribute the wrapper does not
            # define to the wrapped layer. transformers >= 4.57 reads
            # ``decoder_layer.attention_type`` in the model's layer loop (to
            # index ``causal_mask_mapping``); without this the wrapped first
            # layer raises AttributeError for Qwen2.5 / Qwen2.5-VL and other
            # models that select the attention mask per layer.
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("wrapped_module"), name)

        def forward(self, inp, **kwargs):
            inputs[cache["i"]] = inp
            cache["i"] += 1

            # Capture all kwargs generically to support different model architectures
            # This handles model-specific kwargs like:
            # - Llama/Qwen: position_embeddings
            # - Gemma3: position_embeddings_global, position_embeddings_local, cache_position
            # - Common: attention_mask, position_ids, past_key_value, use_cache, etc.
            for key in kwargs:
                if isinstance(kwargs[key], torch.Tensor):
                    cache[key] = kwargs[key]
                else:
                    cache[key] = kwargs[key]

            raise CatcherException
            # cache["attention_mask"] = kwargs["attention_mask"]
            # cache["position_ids"] = kwargs["position_ids"]
            # # cache["position_embeddings"] = kwargs["position_embeddings"]
            # if "position_embeddings" in kwargs:
            #     cache["position_embeddings"] = kwargs["position_embeddings"]
            # elif "position_embeddings_global" in kwargs and "position_embeddings_local" in kwargs:
            #     cache["position_embeddings_global"] = kwargs["position_embeddings_global"]
            #     cache["position_embeddings_local"] = kwargs["position_embeddings_local"]
            # raise CatcherException

    layers: nn.ModuleList = model.layers
    wrapped_layer = Catcher(layers[0])
    layers[0] = wrapped_layer

    original_device = model.model.device

    model.embedding.to(device)

    # device = model.device
    with torch.no_grad():
        for batch in dataloader:
            try:
                model.model(batch[0].to(device))
            except CatcherException:
                # if this exception hits, the Catcher has captured the
                # required values in `cache`
                pass

    if device != "cpu":
        torch.cuda.empty_cache()

    # some cleanup with devices
    layers[0] = wrapped_layer.wrapped_module
    del cache["i"]
    inputs = inputs.cpu()
    model.embedding.to(original_device)  # type: ignore

    inputs = inputs.unsqueeze(1)
    # in forward pass calls, the input is expected to be of shape
    # [1, seq_len, hidden_size]. Since we handle inputs 1 by 1, in the
    # forward function we do input[i] resulting in a shape of [seq_len, hidden_size]
    # which doesn't work. Instead of changing the forward calls which would
    # lead to compatibility issues with vision models, we can reshape the
    # inputs here to [N, 1, seq_len, hidden_size]

    return inputs, cache


def _extract_qwen_vl_decoder_inputs(
    model: Model,
    num_samples: int,
    dataloader,
    device: str = "cpu",
):
    inputs = []
    input_kwargs = {}

    model.gpu()

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.wrapped_module: nn.Module = module

        def __getattr__(self, name):
            # Transparent stand-in: delegate any attribute the wrapper does not
            # define to the wrapped layer. transformers >= 4.57 reads
            # ``decoder_layer.attention_type`` in the model's layer loop (to
            # index ``causal_mask_mapping``); without this the wrapped first
            # layer raises AttributeError for Qwen2.5 / Qwen2.5-VL and other
            # models that select the attention mask per layer.
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("wrapped_module"), name)

        def forward(
            self,
            hidden_states,
            # position_embeddings_global: torch.Tensor,
            # position_embeddings_local: torch.Tensor,
            **kwargs,
        ):
            inputs.append(hidden_states.cpu())

            # input_kwargs["position_embeddings_global"] = position_embeddings_global
            # input_kwargs["position_embeddings_local"] = position_embeddings_local

            for key in kwargs:
                if isinstance(kwargs[key], torch.Tensor):
                    input_kwargs[key] = kwargs[key].cpu()
                else:
                    input_kwargs[key] = kwargs[key]

            raise CatcherException

    layers: nn.ModuleList = model.layers
    wrapped_layer = Catcher(layers[0])
    layers[0] = wrapped_layer

    logger.info("Running forward pass till first decoder layer to collect inputs")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting inputs"):
            try:
                batch = batch.to(device)
                model.model(**batch)
            except CatcherException:
                # if this exception hits, the Catcher has captured the
                # required values into `input_kwargs`
                pass

    if device != "cpu":
        torch.cuda.empty_cache()

    # some cleanup with devices
    layers[0] = wrapped_layer.wrapped_module

    input_kwargs.pop("past_key_values", None)

    model.cpu()
    return torch.cat([x.unsqueeze(0) for x in inputs], dim=0), input_kwargs


def get_calib_dataset(dataset_name, num_samples, split, seqlen, tokenizer):

    valid_keys = {"text", "sentence"}
    dataset_key = None
    dataset_path = Path(dataset_name).expanduser()

    if dataset_path.exists():
        logger.info(
            "GPTQ calibration dataset: using local path '%s' (split=%s, requested_samples=%d)",
            dataset_path.as_posix(),
            split,
            num_samples,
        )
        dataset = load_custom_dataset(dataset_path, split=split)
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    else:
        logger.info(
            "GPTQ calibration dataset: using registered dataset '%s' (split=%s, requested_samples=%d)",
            dataset_name,
            split,
            num_samples,
        )
        dataset_provider = DatasetProvider()
        dataset = dataset_provider.get(
            name_or_path=dataset_name, num_samples=num_samples, split=split
        )

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")
    logger.info(
        "GPTQ calibration dataset loaded: name='%s', split=%s, loaded_samples=%d",
        dataset_name,
        split,
        len(dataset),
    )

    train_loader = []
    random.seed(42)
    for key_ in valid_keys:
        if key_ in dataset.features:
            dataset_key = key_
            break

    if dataset_key is None:
        raise ValueError(
            f"Invalid key for dataset. A valid key should befrom {dataset.features}"
        )

    raw_text = tokenizer("\n\n".join(dataset[dataset_key]), return_tensors="pt")

    if seqlen >= raw_text.input_ids.shape[1]:
        raise ValueError(
            f"Sequence length {seqlen} is too long for input"
            f"length {raw_text.input_ids.shape[1]}"
        )

    for _ in range(num_samples):
        i = random.randint(0, raw_text.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = raw_text.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        train_loader.append((inp, tar))
    return train_loader


def _resolve_llm_calibration_split(dataset_name: str) -> str:
    if Path(dataset_name).expanduser().exists():
        return "train"
    return GPTQConfig["split"][dataset_name]


def get_vlm_calib_dataset(
    processor,
    dataset_name: str,
    num_samples: int = 128,
    split: str = "train",
    oversample_factor: int = 3,
    seed: int | None = None,
):
    return build_vlm_calib_dataset(
        processor=processor,
        dataset_name=dataset_name,
        num_samples=num_samples,
        split=split,
        oversample_factor=oversample_factor,
        seed=seed,
        log_prefix="GPTQ VLM calibration dataset",
    )


class Gptq(Ptq):
    def __init__(self, config: Config):
        super().__init__(config)

        self._device = config.device
        self._output_dir = config.output_dir

        self._dataset = None
        self._num_samples = self.config.num_samples
        self._dataset_name = self.config.dataset_name

        self._seqlen: int = GPTQConfig["seqlen"]
        self._percdamp = GPTQConfig["percdamp"]
        self._act_order = GPTQConfig["act_order"]
        self._static_groups = GPTQConfig["static_groups"]

    def _create_quantizers(
        self,
        subset,
        parent_layer_name: str,
        q_config: QConfigOptions,
        bit_config: dict[str, int] | None = None,
    ) -> dict[str, GPTQ_Quantizer]:
        """Create and configure GPTQ quantizers for layer components."""
        quantizers = {}

        default_bit_width = q_config.n_bits
        symmetric = (
            not q_config.offset_enabled
        )  # offset_enabled: True would be asymmetric quantization

        for name in subset:
            full_name = f"{parent_layer_name}.{name}"

            bit_width = (
                default_bit_width
                if bit_config is None
                else bit_config.get(full_name, default_bit_width)
            )

            quantizer = GPTQ_Quantizer(subset[name])
            quantizer.quantizer = Quantizer()
            quantizer.quantizer.configure(
                bit_width, perchannel=True, sym=symmetric, mse=False
            )
            quantizers[name] = quantizer

        return quantizers

    def _collect_statistics(
        self,
        layer: nn.Module,
        subset: dict[str, nn.Module],
        quantizers: dict[str, GPTQ_Quantizer],
        inputs: torch.Tensor,
        input_kwargs: dict[str, torch.Tensor],
    ):
        def add_batch(name):
            return lambda _, inp, out: quantizers[name].add_batch(inp[0].data, out.data)

        handles = []
        for name in subset:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(inputs.shape[0]):
            layer(inputs[j].to(self._device), **input_kwargs)[0]

        for h in handles:
            h.remove()

    @torch.no_grad()
    def process_layers(
        self,
        layers: nn.ModuleList,
        layers_name_prefix: str,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        input_kwargs: dict[str, Any],
        interface: ModuleInterface,
        q_config: QConfigOptions,
        distributed: bool,
        rank: int,
        world_size: int,
    ) -> dict[str, GPTQ_Quantizer]:
        quantizers = {}

        recursive_map_to_device(input_kwargs, self._device)

        for i in tqdm(range(len(layers)), disable=distributed and rank != 0):
            layer_name = f"{layers_name_prefix}.{i}"
            layer_start = time.perf_counter()
            logger.info("Quantizing layer: %s", layer_name)
            layer = layers[i].to(self._device)

            full = self.find_layers(layer)
            sequential = [list(full.keys())]
            for names in sequential:
                subset = {n: full[n] for n in names}

                layer_quantizers = self._create_quantizers(
                    subset, layer_name, q_config, interface.bit_allocation
                )

                stats_start = time.perf_counter()
                self._collect_statistics(
                    layer=layer,
                    subset=subset,
                    quantizers=layer_quantizers,
                    inputs=inputs,
                    input_kwargs=input_kwargs,
                )
                logger.info(
                    "Collected GPTQ statistics for %s in %.2fs",
                    layer_name,
                    time.perf_counter() - stats_start,
                )

                for name in subset:
                    sublayer_name = f"{layer_name}.{name}"
                    sublayer_start = time.perf_counter()
                    logger.info("Quantizing sub layer: %s", sublayer_name)

                    _sync_quantizer_stats(
                        layer_quantizers[name], sync_across_ranks=distributed
                    )
                    if not distributed or rank == 0:
                        quant_start = time.perf_counter()
                        layer_quantizers[name].fasterquant(
                            percdamp=self._percdamp,
                            groupsize=q_config.group_size,
                            actorder=self._act_order,
                            static_groups=self._static_groups,
                        )
                        logger.info(
                            "Finished GPTQ solve for %s in %.2fs",
                            sublayer_name,
                            time.perf_counter() - quant_start,
                        )
                    if distributed and world_size > 1 and dist.is_initialized():
                        # Broadcast weights from rank0 so all ranks stay in sync.
                        dist.broadcast(subset[name].weight.data, src=0)
                    if not distributed or rank == 0:
                        quantizers["model.layers.%d.%s" % (i, name)] = layer_quantizers[
                            name
                        ].quantizer
                    layer_quantizers[name].free()
                    logger.info(
                        "Completed sub layer: %s in %.2fs",
                        sublayer_name,
                        time.perf_counter() - sublayer_start,
                    )

                del layer_quantizers

            replay_start = time.perf_counter()
            for j in range(inputs.shape[0]):
                outputs[j] = layer(inputs[j].to(self._device), **input_kwargs)[0].cpu()
            logger.info(
                "Replayed quantized layer outputs for %s in %.2fs",
                layer_name,
                time.perf_counter() - replay_start,
            )

            layers[i] = layer.cpu()
            inputs, outputs = outputs, inputs

            logger.info(
                "Finished layer: %s in %.2fs",
                layer_name,
                time.perf_counter() - layer_start,
            )

            if self._device != "cpu":
                torch.cuda.empty_cache()

        recursive_map_to_device(input_kwargs, "cpu")

        return quantizers

    @torch.no_grad()
    def forward(self, interface: ModuleInterface, **kwargs):
        model = interface.model

        assert isinstance(model.model, PreTrainedModel)

        enable_distributed()
        init_distributed_if_needed()
        distributed = is_distributed()
        rank = get_rank()
        world_size = get_world_size()
        local_rank = get_local_rank()

        if distributed and torch.cuda.is_available() and self._device != "cpu":
            # Bind this process to its local GPU in multi-GPU runs.
            self._device = f"cuda:{local_rank}"
            torch.cuda.set_device(local_rank)
            model.device = self._device

        if distributed:
            if rank != 0:
                return interface
            logger.warning(
                "GPTQ: distributed launch detected; running on rank 0 only "
                "because multi-rank GPTQ collectives are unstable in this path."
            )
            distributed = False
            world_size = 1

        if interface.bit_allocation is not None:
            logger.info(
                "Found Bit Allocation Config in `interface`. Using"
                " `interface.bit_allocation` for GPTQ quantizers"
            )

        active_num_samples = self._num_samples

        if model.meta.model_type == ModelType.LLM:
            tokenizer = interface.tokenizer
            assert tokenizer is not None

            self._dataset = get_calib_dataset(
                dataset_name=self._dataset_name,
                num_samples=self._num_samples,
                split=_resolve_llm_calibration_split(self._dataset_name),
                seqlen=self._seqlen,
                tokenizer=tokenizer,
            )
        elif model.meta.model_type == ModelType.VLM:
            processor = interface.processor
            assert processor is not None

            vlm_calib_dataset = resolve_vlm_calibration_dataset(self._dataset_name)
            if vlm_calib_dataset != self._dataset_name:
                logger.info(
                    "GPTQ VLM calibration dataset: using default '%s' because "
                    "ptq.dataset_name='%s' is not a local path",
                    vlm_calib_dataset,
                    self._dataset_name,
                )

            self._dataset = get_vlm_calib_dataset(
                processor,
                dataset_name=vlm_calib_dataset,
                num_samples=self.config.num_samples,
                seed=42 if distributed else None,
            )
            active_num_samples = len(self._dataset)
            if active_num_samples == 0:
                raise ValueError("No VLM calibration samples available for GPTQ.")

        use_cache = model.model_config.use_cache
        model.model_config.use_cache = False

        decoder_layers = model.layers
        decoder_layers_prefix = model.meta.layers

        if model.is_vision_model() and self.config.is_vision_enabled():
            assert (
                model.meta.vision_layers is not None and model.vision_layers is not None
            ), "Expecting model.vision_layers to not be None"

            vision_layers = model.vision_layers
            vision_layers_prefix = model.meta.vision_layers

            encoder_inputs, encoder_input_kwargs = _extract_qwen_vl_encoder_inputs(
                model,
                active_num_samples,
                self._dataset,
                device=self._device,
            )

            assert len(encoder_inputs) == active_num_samples, (
                "inputs don't align with batch size"
            )
            start, end = _shard_indices(encoder_inputs.shape[0], world_size, rank)
            # Shard encoder calibration inputs across ranks.
            encoder_inputs = encoder_inputs[start:end]
            encoder_outputs = torch.zeros_like(encoder_inputs)
            quantizers = self.process_layers(
                vision_layers,
                vision_layers_prefix,
                encoder_inputs,
                encoder_outputs,
                encoder_input_kwargs,
                interface,
                self.w_qconfig.vision,
                distributed,
                rank,
                world_size,
            )

        match model.meta.model_type:
            case ModelType.VLM:
                decoder_inputs, decoder_input_kwargs = _extract_qwen_vl_decoder_inputs(
                    model, active_num_samples, self._dataset, device=self._device
                )
                start, end = _shard_indices(decoder_inputs.shape[0], world_size, rank)
                # Shard decoder calibration inputs across ranks.
                decoder_inputs = decoder_inputs[start:end]
                decoder_outputs = torch.zeros_like(decoder_inputs)
            case ModelType.LLM:
                decoder_inputs, decoder_input_kwargs = _extract_llama_decoder_inputs(
                    model,
                    self._num_samples,
                    self._seqlen,
                    self._dataset,
                    device=self._device,
                )
                start, end = _shard_indices(decoder_inputs.shape[0], world_size, rank)
                # Shard decoder calibration inputs across ranks.
                decoder_inputs = decoder_inputs[start:end]
                decoder_outputs = torch.zeros_like(decoder_inputs)

        quantizers = self.process_layers(
            decoder_layers,
            decoder_layers_prefix,
            decoder_inputs,
            decoder_outputs,
            decoder_input_kwargs,
            interface,
            self.w_qconfig.language,
            distributed,
            rank,
            world_size,
        )

        model.model_config.use_cache = use_cache

        interface.model = model
        interface.quant_params = quantizers
        return interface

    def find_layers(
        self, layer, layers=[nn.Conv2d, nn.Linear], name=""
    ) -> dict[str, nn.Module]:
        if type(layer) in layers:
            return {name: layer}
        res = {}
        for name1, child in layer.named_children():
            res.update(
                self.find_layers(
                    child,
                    layers=layers,
                    name=name + "." + name1 if name != "" else name1,
                )
            )
        return res
