# Copyright (c) 2026 Mengzhao Chen
# Licensed under the MIT License.
# See: https://github.com/OpenGVLab/EfficientQAT/blob/main/datautils_e2e.py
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

## code from qlora
import copy
import os
from dataclasses import dataclass
from enum import Enum
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Sequence

import numpy as np
import torch
import transformers
from datasets import DatasetDict, load_dataset
from fontTools.misc.py23 import SimpleNamespace
from torch.nn.utils.rnn import pad_sequence
from transformers import default_data_collator
from transformers.tokenization_utils import PreTrainedTokenizer

from GenAIQuant.utils import load_custom_dataset

if TYPE_CHECKING:
    from datasets import Dataset

from GenAIQuant.logger import logger

IGNORE_INDEX = -100
DEFAULT_PAD_TOKEN = "[PAD]"
DO_TRAIN = True
DO_EVAL = False
DO_PREDICT = False
PREDICT_WITH_GENERATE = False
GROUP_BY_LENGTH = False
SOURCE_MAX_LEN = 1024
TARGET_MAX_LEN = 256
TRAIN_ON_SOURCE = False
PREPROCESSING_NUM_WORKERS = 32
OVERWRITE_CACHE = False

DATASET_CACHE_DIR = Path(
    os.environ.get("GenAIQuant_DATASET_CACHE", "./cache/hf_datasets")
).expanduser()
DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DataCollatorForCausalLM(object):
    tokenizer: transformers.PreTrainedTokenizer
    source_max_len: int = SOURCE_MAX_LEN
    target_max_len: int = TARGET_MAX_LEN
    train_on_source: bool = TRAIN_ON_SOURCE
    predict_with_generate: bool = PREDICT_WITH_GENERATE

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # Extract elements
        sources = [
            f"{self.tokenizer.bos_token}{example['input']}" for example in instances
        ]
        targets = [
            f"{example['output']}{self.tokenizer.eos_token}" for example in instances
        ]
        # Tokenize
        tokenized_sources_with_prompt = self.tokenizer(
            sources,
            max_length=self.source_max_len,
            truncation=True,
            add_special_tokens=False,
        )
        tokenized_targets = self.tokenizer(
            targets,
            max_length=self.target_max_len,
            truncation=True,
            add_special_tokens=False,
        )
        # Build the input and labels for causal LM
        input_ids = []
        labels = []
        for tokenized_source, tokenized_target in zip(
            tokenized_sources_with_prompt["input_ids"], tokenized_targets["input_ids"]
        ):
            if not self.predict_with_generate:
                input_ids.append(torch.tensor(tokenized_source + tokenized_target))
                if not self.train_on_source:
                    labels.append(
                        torch.tensor(
                            [IGNORE_INDEX for _ in range(len(tokenized_source))]
                            + copy.deepcopy(tokenized_target)
                        )
                    )
                else:
                    labels.append(
                        torch.tensor(copy.deepcopy(tokenized_source + tokenized_target))
                    )
            else:
                input_ids.append(torch.tensor(tokenized_source))
        # Apply padding
        input_ids = pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = (
            pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
            if not self.predict_with_generate
            else None
        )
        data_dict = {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
        }
        if labels is not None:
            data_dict["labels"] = labels
        return data_dict


ALPACA_PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that"
        " provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response: "
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response: "
    ),
}


def extract_alpaca_dataset(example):
    if example.get("input", "") != "":
        prompt_format = ALPACA_PROMPT_DICT["prompt_input"]
    else:
        prompt_format = ALPACA_PROMPT_DICT["prompt_no_input"]
    return {"input": prompt_format.format(**example)}


def load_data(dataset_name: str, args) -> Dataset | DatasetDict | list:
    if dataset_name == "alpaca":
        return load_dataset("tatsu-lab/alpaca", cache_dir=str(DATASET_CACHE_DIR))

    elif dataset_name == "oasst1":
        return load_dataset(
            "timdettmers/openassistant-guanaco", cache_dir=str(DATASET_CACHE_DIR)
        )
    elif dataset_name == "deita-6k":
        dataset = load_dataset(
            "hkust-nlp/deita-6k-v0", split="train", cache_dir=str(DATASET_CACHE_DIR)
        )
        dataset = [row for row in dataset]
        return dataset
    elif dataset_name == "deita-10k":
        dataset = load_dataset(
            "hkust-nlp/deita-10k-v0",
            split="train",
            cache_dir=str(DATASET_CACHE_DIR),
        )
        dataset = [row for row in dataset]
        return dataset
    elif dataset_name == "c4":
        dataset = load_dataset(
            "allenai/c4",
            "allenai--c4",
            data_files={
                "train": "en/c4-train.00000-of-01024.json.gz",
                "validation": "en/c4-validation.00000-of-00008.json.gz",
            },
            cache_dir=str(DATASET_CACHE_DIR),
        )

        return dataset
    elif dataset_name == "redpajama":
        dataset = load_dataset(
            # "togethercomputer/RedPajama-Data-1T",
            "konwoo/RedPajama-Data-1T-Sample-subset10000",
            cache_dir=str(DATASET_CACHE_DIR),
        )

        if "validation" not in dataset.keys():
            validation_split = args.eval_dataset_size or 64
            train_split = dataset["train"]
            max_test_size = max(1, min(len(train_split) - 1, validation_split))
            split = train_split.train_test_split(
                test_size=max_test_size, seed=0, shuffle=True
            )
            dataset = DatasetDict(
                {"train": split["train"], "validation": split["test"]}
            )
        return dataset
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not implemented yet.")


class DatasetFormat(str, Enum):
    ALPACA = "alpaca"
    OASST1 = "oasst1"
    PRETRAINING = "pt"


def format_dataset(
    dataset,
    dataset_format: str | None,
    dataset_name: str,
    tokenizer: PreTrainedTokenizer,
    pretraining_context_length: int = 2048,
):
    _PRETRAINING_DATASETS = {"c4", "redpajama"}
    _ALPACA_DATASETS = {"alpaca", "alpaca-clean"}
    _OASSTI_DATASETS = {"oasst1"}

    if dataset_format is None and dataset_name in _ALPACA_DATASETS:
        dataset_format = DatasetFormat.ALPACA
    elif dataset_format is None and dataset_name in _OASSTI_DATASETS:
        dataset_format = DatasetFormat.OASST1
    elif dataset_format is None and dataset_name in _PRETRAINING_DATASETS:
        dataset_format = DatasetFormat.PRETRAINING

    if dataset_format == DatasetFormat.ALPACA:
        dataset = dataset.map(extract_alpaca_dataset, remove_columns=["instruction"])

    elif dataset_format == DatasetFormat.OASST1:
        dataset = dataset.map(
            lambda x: {
                "input": "",
                "output": x["text"],
            }
        )

    elif dataset_format == DatasetFormat.PRETRAINING:
        block_size = pretraining_context_length
        column_names = list(dataset["train"].features)
        text_column_name = "text" if "text" in column_names else column_names[0]

        def tokenize_function(examples):
            output = tokenizer(examples[text_column_name])
            return output

        assert isinstance(dataset, DatasetDict)
        tokenized_datasets = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=column_names,
            num_proc=PREPROCESSING_NUM_WORKERS,
            load_from_cache_file=not OVERWRITE_CACHE,
            desc="Running tokenizer on dataset",
        )

        def group_texts(examples):
            # Concatenate all texts.
            concatenated_examples = {
                k: list(chain(*examples[k])) for k in examples.keys()
            }
            total_length = len(concatenated_examples[list(examples.keys())[0]])
            # We drop the small remainder, we could add padding if the model supported
            # it instead of this drop, you can ustomize this part to your needs.
            if total_length >= block_size:
                total_length = (total_length // block_size) * block_size
            # Split by chunks of max_len.
            result = {
                k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
                for k, t in concatenated_examples.items()
            }
            result["labels"] = result["input_ids"].copy()
            return result

        dataset = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=PREPROCESSING_NUM_WORKERS,
            load_from_cache_file=not OVERWRITE_CACHE,
            desc=f"Grouping texts in chunks of {block_size}",
        )

    else:
        raise ValueError(f"Invalid dataset format: {dataset_format}")

    # Remove unused columns for instruction-tuning
    if dataset_format != DatasetFormat.PRETRAINING:
        dataset = dataset.remove_columns(
            [
                col
                for col in dataset.column_names["train"]
                if col not in ["input", "output"]
            ]
        )

    return dataset


def _sanitize_path(path: str) -> str:
    """
    Convert a file path string into a safe key by replacing
    path separators and other problematic characters with underscores.
    """
    import re

    # Replace path separators and other problematic characters
    sanitized = re.sub(r'[\\/:*?"<>|]', "_", path)
    return sanitized


def make_data_module(
    tokenizer: transformers.PreTrainedTokenizer, e2e_config: SimpleNamespace
) -> Dict:
    """
    Make dataset and collator for supervised fine-tuning or continue pre-train.
    """

    do_train = getattr(e2e_config, "do_train", DO_TRAIN)
    do_eval = getattr(e2e_config, "do_eval", DO_EVAL)
    do_predict = getattr(e2e_config, "do_predict", DO_PREDICT)

    predict_with_generate = getattr(
        e2e_config, "predict_with_generate", PREDICT_WITH_GENERATE
    )
    group_by_length = getattr(e2e_config, "group_by_length", GROUP_BY_LENGTH)
    source_max_len = getattr(
        e2e_config,
        "source_max_len",
        getattr(e2e_config, "pt_context_len", SOURCE_MAX_LEN),
    )

    target_max_len = getattr(e2e_config, "target_max_len", TARGET_MAX_LEN)
    train_on_source = getattr(e2e_config, "train_on_source", TRAIN_ON_SOURCE)
    train_dataset = None
    eval_dataset = None

    # Load dataset.
    logger.info(f"loading {e2e_config.dataset_name}")

    dataset_path = Path(e2e_config.dataset_name)

    if dataset_path.exists():
        cache_dir = "./cache"
        cache_dataloader = (
            f"{cache_dir}/e2e_dataloader_{_sanitize_path(e2e_config.dataset_name)}"
            f"_{source_max_len}.cache"
        )

        if os.path.exists(cache_dataloader):
            dataset = torch.load(cache_dataloader, weights_only=False)
            logger.info(f"load dataset from {cache_dataloader}")
        else:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)

            dataset = load_custom_dataset(dataset_path)
            dataset_dict = DatasetDict({"train": dataset})

            dataset = format_dataset(
                dataset_dict,
                DatasetFormat.PRETRAINING,
                e2e_config.dataset_name,
                tokenizer,
                source_max_len,
            )
            torch.save(dataset, cache_dataloader)

    elif e2e_config.dataset_name in ["c4", "redpajama"]:
        cache_dir = "./cache"
        cache_dataloader = (
            f"{cache_dir}/e2e_dataloader_{e2e_config.dataset_name}_{source_max_len}.cache"
        )
        if os.path.exists(cache_dataloader):
            dataset = torch.load(cache_dataloader, weights_only=False)
            logger.info(f"load dataset from {cache_dataloader}")
        else:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)

            dataset = load_data(e2e_config.dataset_name, e2e_config)
            dataset = format_dataset(
                dataset,
                DatasetFormat.PRETRAINING,
                dataset_name=e2e_config.dataset_name,
                tokenizer=tokenizer,
                pretraining_context_length=source_max_len,
            )

            torch.save(dataset, cache_dataloader)

    elif e2e_config.dataset_name in ["deita-6k", "deita-10k"]:
        # Split train/eval for deita datasets
        raw_data = load_data(e2e_config.dataset_name, e2e_config)
        np.random.seed(0)
        train_raw_data = raw_data
        perm = np.random.permutation(len(raw_data))
        split = int(len(perm) * 0.98)
        train_indices = perm[:split]
        eval_indices = perm[split:]
        train_raw_data = [raw_data[i] for i in train_indices]
        eval_raw_data = [raw_data[i] for i in eval_indices]
        logger.info(f"#train {len(train_raw_data)}, #eval {len(eval_raw_data)}")

        # FIXME
        # Looks like this import is not valid
        from deita_dataset.train import LazySupervisedDataset, SupervisedDataset

        dataset_cls = LazySupervisedDataset
        train_dataset = dataset_cls(
            train_raw_data,
            tokenizer=tokenizer,
            conv_template=e2e_config.conv_temp,
            mask_user=True,
        )
        eval_dataset = dataset_cls(
            eval_raw_data,
            tokenizer=tokenizer,
            conv_template=e2e_config.conv_temp,
            mask_user=True,
        )

    elif e2e_config.dataset_name == "mix_deita_redpajama":
        cache_dir = "./cache"
        cache_dataloader = (
            f"{cache_dir}/dataloader_{e2e_config.dataset_name}_{source_max_len}.cache"
        )

        if os.path.exists(cache_dataloader):
            dataset = torch.load(cache_dataloader)
            logger.info(f"load dataset from {cache_dataloader}")
        else:
            deita_dataset = load_data("deita-10k", e2e_config)
            np.random.seed(0)
            from datasets import Dataset, concatenate_datasets

            # FIXME
            # Looks like this import is not valid
            from deita_dataset.train import SupervisedDataset

            logger.info("tokenizr deita, need a long time.")
            deita_dataset = SupervisedDataset(
                deita_dataset,
                tokenizer=tokenizer,
                conv_template=e2e_config.conv_temp,
                mask_user=True,
            )
            deita_dataset = Dataset.from_dict(
                {
                    "input_ids": deita_dataset.input_ids,
                    "labels": deita_dataset.labels,
                    "attention_mask": deita_dataset.attention_mask,
                }
            )
            dataset = load_data("redpajama", e2e_config)
            redpajama_dataset = format_dataset(
                dataset, "pt", e2e_config.dataset_name, tokenizer, source_max_len
            )

            train_dataset = concatenate_datasets(
                [
                    deita_dataset,
                    redpajama_dataset["train"].select(range(len(deita_dataset))),
                ]
            )
            dataset = {
                "train": train_dataset,
                "validation": redpajama_dataset["validation"],
            }
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            torch.save(dataset, cache_dataloader)

    else:
        dataset = load_data(e2e_config.dataset_name, e2e_config)
        dataset = format_dataset(
            dataset, None, e2e_config.dataset_name, tokenizer, source_max_len
        )

    logger.info(f"Loaded {e2e_config.dataset_name} successfully")

    # Split train/eval, reduce size for other datasets
    if e2e_config.dataset_name not in ["deita-6k", "deita-10k"]:
        if do_eval or do_predict:
            if "eval" in dataset:
                eval_dataset = dataset["eval"]
            elif "validation" in dataset:
                eval_dataset = dataset["validation"]
            else:
                logger.info(
                    "Splitting train dataset in train and validation according to"
                    " `eval_dataset_size`"
                )
                dataset = dataset["train"].train_test_split(
                    test_size=(
                        getattr(e2e_config, "eval_dataset_size", None)
                        or getattr(e2e_config, "val_size", None)
                        or 0.1
                    ),
                    shuffle=True,
                    seed=42,
                )
                eval_dataset = dataset["test"]
            max_eval_samples = getattr(e2e_config, "max_eval_samples", None) or getattr(
                e2e_config, "val_size", None
            )
            if (
                max_eval_samples is not None
                and len(eval_dataset) > max_eval_samples
            ):
                eval_dataset = eval_dataset.select(range(max_eval_samples))
            if group_by_length:
                eval_dataset = eval_dataset.map(
                    lambda x: {"length": len(x["input"]) + len(x["output"])}
                )
        if do_train:
            train_dataset = dataset["train"]
            train_dataset = train_dataset.shuffle(seed=0)

            max_train_samples = getattr(
                e2e_config, "max_train_samples", None
            ) or getattr(e2e_config, "train_size", None)
            if (
                max_train_samples is not None
                and len(train_dataset) > max_train_samples
            ):
                train_dataset = train_dataset.select(range(max_train_samples))
            if group_by_length:
                train_dataset = train_dataset.map(
                    lambda x: {"length": len(x["input"]) + len(x["output"])}
                )

    default_collater_datasets = {
        "c4",
        "redpajama",
        "deita-6k",
        "deita-10k",
        "mix_deita_redpajama",
    }

    if e2e_config.dataset_name in default_collater_datasets or dataset_path.exists():
        data_collator = default_data_collator
    else:
        data_collator = DataCollatorForCausalLM(
            tokenizer=tokenizer,
            source_max_len=source_max_len,
            target_max_len=target_max_len,
            train_on_source=train_on_source,
            predict_with_generate=predict_with_generate,
        )

    return {
        "train_dataset": train_dataset if do_train else None,
        "eval_dataset": eval_dataset if do_eval else None,
        "predict_dataset": eval_dataset if do_predict else None,
        "data_collator": data_collator,
    }
