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

import itertools
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from datasets import load_dataset

from GenAIQuant.logger import logger
from GenAIQuant.utils.custom_data import load_custom_vlm_dataset

if TYPE_CHECKING:
    from torch import Tensor


DEFAULT_VLM_CALIB_DATASET = "HuggingFaceH4/llava-instruct-mix-vsft"


def resolve_vlm_calibration_dataset(
    dataset_name: str,
    default_dataset: str = DEFAULT_VLM_CALIB_DATASET,
) -> str:
    dataset_path = Path(dataset_name).expanduser()
    if dataset_path.exists():
        return dataset_path.as_posix()
    return default_dataset


def _sample_caption(sample: dict[str, Any], caption_col: str | None) -> str:
    caption = sample.get(caption_col, "") if caption_col is not None else ""
    if isinstance(caption, (list, tuple)):
        caption = next(
            (item for item in caption if isinstance(item, str) and item.strip()),
            "",
        )
    elif caption is None:
        caption = ""
    elif not isinstance(caption, str):
        caption = str(caption)
    return caption.strip()


def build_vlm_calib_dataset(
    processor,
    dataset_name: str,
    num_samples: int = 128,
    split: str = "train",
    oversample_factor: int = 3,
    seed: int | None = None,
    log_prefix: str = "VLM calibration dataset",
) -> list[dict[str, Tensor]]:
    dataset_path = Path(dataset_name).expanduser()
    is_local_dataset = dataset_path.exists()

    if is_local_dataset:
        logger.info(
            "%s: using local path '%s' (split=%s, requested_samples=%d)",
            log_prefix,
            dataset_path.as_posix(),
            split,
            num_samples,
        )
        train_data, _, image_col, caption_col = load_custom_vlm_dataset(
            dataset_path,
            train_split=split,
            val_split="validation",
            seed=seed or 0,
        )
        if len(train_data) == 0:
            raise ValueError("Local VLM dataset is empty.")

        sample_count = min(len(train_data), num_samples * oversample_factor)
        indices = list(range(len(train_data)))
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(indices)
        else:
            random.shuffle(indices)
        sampled_list = [train_data[int(idx)] for idx in indices[:sample_count]]
    else:
        logger.info(
            "%s: using Hugging Face dataset '%s' (split=%s, requested_samples=%d)",
            log_prefix,
            dataset_name,
            split,
            num_samples,
        )
        streamed_dataset = load_dataset(dataset_name, split=split, streaming=True)
        sampled_iter = itertools.islice(streamed_dataset, num_samples * oversample_factor)
        sampled_list = list(sampled_iter)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(sampled_list)
        else:
            random.shuffle(sampled_list)

    logger.info("Downloaded %d samples", len(sampled_list))

    calib_data: list[dict[str, Tensor]] = []
    for sample in sampled_list:
        if len(calib_data) == num_samples:
            break

        if is_local_dataset:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "resized_width": 336,
                            "resized_height": 336,
                            "image": sample.get(image_col),
                        },
                        {"type": "text", "text": _sample_caption(sample, caption_col)},
                    ],
                }
            ]
        else:
            messages = []
            for turn in sample["messages"]:
                content = []
                for item in turn["content"]:
                    if item["type"] == "text" and item["text"] is not None:
                        content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image":
                        image = sample["images"][item["index"]]
                        content.append(
                            {
                                "type": "image",
                                "resized_width": 336,
                                "resized_height": 336,
                                "image": image,
                            }
                        )
                messages.append({"role": turn["role"], "content": content})

        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        try:
            from qwen_vl_utils import process_vision_info

            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=prompt,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except Exception as exc:
            sample_kind = "local VLM sample" if is_local_dataset else "VLM sample"
            logger.warning(
                "Found an invalid %s with error: %s. Skipping this sample",
                sample_kind,
                exc,
            )
            continue

        calib_data.append(inputs)

    if len(calib_data) == 0:
        raise ValueError(
            f"Could not collect any VLM calibration samples from '{dataset_name}'."
        )

    # Some VLM processors (notably Qwen3-VL on the
    # HuggingFaceH4/llava-instruct-mix-vsft mix) return ``attention_mask`` for
    # the POST-expansion sequence (vision tokens already unrolled) while
    # ``input_ids`` still carries the single image-placeholder token. The
    # model's ``get_rope_index`` then crashes because input_token_type (derived
    # from input_ids) and attention_mask have different lengths. Rebuild
    # attention_mask from input_ids so the two stay in lock-step. Fall back to
    # ``pad_token_id`` (not ``pad_token_type_id``, which is the BERT-style
    # segment id and is None for most VLM tokenizers).
    pad_token_id = (
        processor.tokenizer.pad_token_id
        if processor.tokenizer.pad_token_id is not None
        else processor.tokenizer.eos_token_id
    )
    for data in calib_data:
        ids_len = data["input_ids"].shape[1]
        mask_len = data["attention_mask"].shape[1]
        if mask_len != ids_len:
            logger.debug(
                "Reconciling attention_mask (%d) to input_ids length (%d)",
                mask_len,
                ids_len,
            )
            data["attention_mask"] = torch.ones_like(data["input_ids"])

    max_seqlen = max([x["input_ids"].shape[1] for x in calib_data])
    for data in calib_data:
        seqlen = data["input_ids"].shape[1]
        pad_amount = max_seqlen - seqlen
        if pad_amount <= 0:
            continue
        data["input_ids"] = torch.nn.functional.pad(
            data["input_ids"], (0, pad_amount), value=pad_token_id
        )
        data["attention_mask"] = torch.nn.functional.pad(
            data["attention_mask"], (0, pad_amount), value=0  # mask the pad
        )
        for key in ("mm_token_type_ids", "token_type_ids"):
            value = data.get(key)
            if (
                isinstance(value, torch.Tensor)
                and value.dim() == 2
                and value.shape[1] == seqlen
            ):
                data[key] = torch.nn.functional.pad(value, (0, pad_amount), value=0)

    if len(calib_data) < num_samples:
        logger.warning(
            "Requested %d VLM calibration samples but only obtained %d from %s. "
            "Continuing with available samples.",
            num_samples,
            len(calib_data),
            dataset_name,
        )
    logger.info("Obtained %d samples from %s", len(calib_data), dataset_name)
    return calib_data
