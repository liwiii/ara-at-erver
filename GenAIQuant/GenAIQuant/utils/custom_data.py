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

import json
from pathlib import Path
from typing import Literal, Sequence, overload

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from datasets import Image as HFImage

from GenAIQuant.logger import logger


class DatasetValidationError(Exception):
    """Raised wehn dataset validation fails"""

    pass


def validate_dataset_format(data: dict) -> None:
    required_keys = {
        "features",
        "rows",
        "num_rows_total",
        "num_rows_per_page",
        "partial",
    }

    missing = required_keys - set(data.keys())
    if missing:
        raise DatasetValidationError(f"Missing top-level keys: {missing}")

    # Validate features
    features = data["features"]
    if not isinstance(features, list) or len(features) != 1:
        raise DatasetValidationError("Dataset must contain exactly one feature")

    feature = features[0]
    if feature["name"] != "text":
        raise DatasetValidationError("Feature name must be 'text'")

    if feature["type"]["dtype"] != "string":
        raise DatasetValidationError("Feature dtype must be string")

    # Validate rows
    for row_obj in data["rows"]:
        if "row" not in row_obj:
            raise DatasetValidationError("Row missing 'row' key")

        row = row_obj["row"]

        if "text" not in row:
            raise DatasetValidationError("Row missing 'text' field")

        if not isinstance(row["text"], str):
            raise DatasetValidationError("Row 'text' must be string")

        if "truncated_cells" not in row_obj:
            raise DatasetValidationError("Row missing 'truncated_cells'")


def validate_loaded_dataset(dataset: Dataset) -> None:
    """Validate a loaded HuggingFace Dataset object"""

    # Check that dataset has required column
    if "text" not in dataset.column_names:
        raise DatasetValidationError(
            f"Dataset must have 'text' column. Found columns: {dataset.column_names}"
        )

    # Check that it only has one column (or allow multiple but require 'text')
    if len(dataset.column_names) != 1:
        raise DatasetValidationError(
            "Dataset must contain exactly one column ('text')."
            f"Found: {dataset.column_names}"
        )

    # Validate that the column contains strings
    if len(dataset) > 0:
        sample = dataset[0]["text"]
        if not isinstance(sample, str):
            raise DatasetValidationError(
                f"Column 'text' must contain strings, found: {type(sample)}"
            )

    # Check dataset is not empty
    if len(dataset) == 0:
        raise DatasetValidationError("Dataset is empty")


def _load_from_directory(path: Path, split: str, validate: bool = True) -> Dataset:
    json_files = list(path.glob("*.json")) + list(path.glob("*.jsonl"))
    parquet_files = list(path.glob("*.parquet"))
    csv_files = list(path.glob("*.csv"))

    if json_files:
        dataset = load_dataset(
            "json",
            data_files={split: [str(f) for f in json_files]},
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    if parquet_files:
        dataset = load_dataset(
            "parquet",
            data_files={split: [str(f) for f in parquet_files]},
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    if csv_files:
        dataset = load_dataset(
            "csv",
            data_files={split: [str(f) for f in csv_files]},
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    raise ValueError(f"No supported files found in {path}")


def load_custom_dataset(
    path: str | Path,
    split: str = "train",
    validate: bool = True,
) -> Dataset:
    """
    Load a custom dataset from JSON, JSONL, Parquet, or CSV files.

    Args:
        path: Path to the dataset file or directory
        split: Dataset split name (default: "train")
        validate: Whether to validate the dataset format (default: True)

    Returns:
        Loaded and validated Dataset

    Raises:
        DatasetValidationError: If validation fails
        ValueError: If file format is not supported
    """
    path = Path(path)

    if path.is_dir():
        return _load_from_directory(path, split, validate)

    if path.suffix in [".json", ".jsonl"]:
        dataset = load_dataset(
            "json",
            data_files=str(path),
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    if path.suffix == ".parquet":
        dataset = load_dataset(
            "parquet",
            data_files=str(path),
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    if path.suffix == ".csv":
        dataset = load_dataset(
            "csv",
            data_files=str(path),
            split=split,
        )

        if validate:
            validate_loaded_dataset(dataset)

        return dataset

    raise ValueError(f"Unsupported dataset format: {path}")


IMAGE_COLUMN_ALIASES = (
    "image",
    "image_path",
    "img",
    "img_path",
    "file_path",
    "filepath",
    "file_name",
    "path",
)

CAPTION_COLUMN_ALIASES = (
    "caption",
    "text",
    "answer",
    "description",
    "summary",
    "label",
    "sentence",
)

NON_CAPTION_COLUMNS = {
    "id",
    "question_id",
    "image_id",
    "file_name",
    "filename",
    "coco_url",
    "url",
    "height",
    "width",
    "license",
    "date_captured",
}


def _column_names(dataset: Dataset | DatasetDict) -> list[str]:
    if isinstance(dataset, DatasetDict):
        sample = dataset.get("train") or next(iter(dataset.values()))
        return list(sample.column_names)
    return list(dataset.column_names)


def _dataset_features(dataset: Dataset | DatasetDict):
    if isinstance(dataset, DatasetDict):
        sample = dataset.get("train") or next(iter(dataset.values()))
        return sample.features
    return dataset.features


@overload
def resolve_column_name(
    dataset: Dataset | DatasetDict,
    requested: str,
    label_or_aliases: str | Sequence[str],
    label: str | None = None,
    required: Literal[True] = True,
    allow_fallback_string: bool = False,
    exclude: set[str] | None = None,
) -> str:
    ...


@overload
def resolve_column_name(
    dataset: Dataset | DatasetDict,
    requested: str,
    label_or_aliases: str | Sequence[str],
    label: str | None = None,
    *,
    required: Literal[False],
    allow_fallback_string: bool = False,
    exclude: set[str] | None = None,
) -> str | None:
    ...


def resolve_column_name(
    dataset: Dataset | DatasetDict,
    requested: str,
    label_or_aliases: str | Sequence[str],
    label: str | None = None,
    required: bool = True,
    allow_fallback_string: bool = False,
    exclude: set[str] | None = None,
) -> str | None:
    if isinstance(label_or_aliases, str):
        label = label_or_aliases
        aliases = CAPTION_COLUMN_ALIASES
    else:
        aliases = tuple(label_or_aliases)
        label = label or requested
    names = _column_names(dataset)
    if requested in names:
        return requested
    for name in aliases:
        if name in names:
            logger.info(
                "VL dataset: using %s column '%s'.",
                label,
                name,
            )
            return name
    if allow_fallback_string:
        exclude = exclude or set()
        features = _dataset_features(dataset)
        string_candidates = [
            col
            for col, feature in features.items()
            if getattr(feature, "dtype", None) in ("string", "large_string")
            and col not in exclude
            and col not in NON_CAPTION_COLUMNS
        ]
        if string_candidates:
            chosen = string_candidates[0]
            logger.warning(
                "VL dataset: using fallback %s column '%s' (no alias matched).",
                label,
                chosen,
            )
            return chosen
    if not required:
        logger.warning(
            "VL dataset is missing %s column. Looked for '%s' and aliases %s. "
            "Continuing with empty %s values.",
            label,
            requested,
            list(aliases),
            label,
        )
        return None
    raise ValueError(
        f"VL dataset is missing required {label} column. "
        f"Looked for '{requested}' and aliases {list(aliases)}. "
        f"Available columns: {names}"
    )


def resolve_image_column(dataset: Dataset | DatasetDict) -> str:
    features = _dataset_features(dataset)
    image_columns = [
        name for name, feature in features.items() if isinstance(feature, HFImage)
    ]
    if image_columns:
        if "image" in image_columns:
            return "image"
        chosen = image_columns[0]
        logger.warning(
            "VL dataset: using image column '%s' inferred from dataset features.",
            chosen,
        )
        return chosen
    return resolve_column_name(
        dataset,
        "image",
        IMAGE_COLUMN_ALIASES,
        "image",
        required=True,
    )


def _resolve_relative_image_paths(
    dataset: Dataset | DatasetDict, image_column: str, root: Path
) -> Dataset | DatasetDict:
    def _map(row):
        value = row.get(image_column)
        if isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                path = (root / path).resolve()
            return {image_column: str(path)}
        return {image_column: value}

    if isinstance(dataset, DatasetDict):
        return DatasetDict({key: split.map(_map) for key, split in dataset.items()})
    return dataset.map(_map)


def _cast_image_column(
    dataset: Dataset | DatasetDict, image_column: str
) -> Dataset | DatasetDict:
    features = _dataset_features(dataset)
    feature = features.get(image_column)
    if isinstance(feature, HFImage):
        return dataset
    if isinstance(dataset, DatasetDict):
        return DatasetDict(
            {
                key: split.cast_column(image_column, HFImage())
                for key, split in dataset.items()
            }
        )
    return dataset.cast_column(image_column, HFImage())


def _load_tabular_vlm_dataset(path: Path, split: str) -> DatasetDict:
    if path.suffix in {".json", ".jsonl"}:
        builder = "json"
    elif path.suffix == ".csv":
        builder = "csv"
    elif path.suffix == ".parquet":
        builder = "parquet"
    else:
        raise ValueError(f"Unsupported dataset file type: {path}")
    return load_dataset(builder, data_files={split: str(path)})


_LLAVA_PREFERRED_JSONS = (
    "llava_instruct_80k.json",
    "llava_instruct_150k.json",
    "complex_reasoning_77k.json",
    "conversation_58k.json",
    "detail_23k.json",
    "llava_v1_5_mix665k.json",
)
_LLAVA_IMAGE_SUBDIRS = ("train2014", "images", "coco/train2014", "coco/images", ".")


def _select_llava_json(dataset_path: Path) -> Path | None:
    """Return a candidate LLaVA conversation JSON from a file or directory."""
    if dataset_path.is_file():
        return dataset_path if dataset_path.suffix == ".json" else None
    if not dataset_path.is_dir():
        return None
    by_name = {p.name: p for p in dataset_path.glob("*.json")}
    if not by_name:
        return None
    for name in _LLAVA_PREFERRED_JSONS:
        if name in by_name:
            return by_name[name]
    return sorted(by_name.values())[0]


def _looks_like_llava(records) -> bool:
    return (
        isinstance(records, list)
        and len(records) > 0
        and isinstance(records[0], dict)
        and ("conversations" in records[0] or "conversation" in records[0])
    )


def _find_llava_image_dir(root: Path) -> Path:
    for cand in _LLAVA_IMAGE_SUBDIRS:
        d = root / cand
        if d.is_dir():
            return d
    return root


def _detect_coco_prefix(image_dir: Path, sample_image: str | None) -> str:
    """LLaVA COCO JSONs store '000000xxx.jpg' but the files on disk are often
    named 'COCO_train2014_000000xxx.jpg'. Probe one sample to decide a prefix."""
    if not sample_image:
        return ""
    name = str(sample_image)
    if (image_dir / name).exists():
        return ""
    if (image_dir / f"COCO_train2014_{name}").exists():
        return "COCO_train2014_"
    return ""


def _resolve_llava_image_source(
    root: Path, image_dir: Path, records: list
) -> tuple[str, Path, str]:
    sample_image = next(
        (str(r["image"]) for r in records if isinstance(r, dict) and r.get("image")),
        None,
    )
    fs_prefix = _detect_coco_prefix(image_dir, sample_image)
    if sample_image and (image_dir / (fs_prefix + sample_image)).exists():
        return "fs", image_dir, fs_prefix

    import zipfile

    for archive in sorted(root.glob("*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
        except Exception:  # pragma: no cover - unreadable archive
            continue
        if sample_image is None:
            continue
        for cand in (
            "train2014/COCO_train2014_",
            "train2014/",
            "COCO_train2014_",
            "",
        ):
            if cand + sample_image in names:
                logger.info(
                    "LLaVA dataset: reading images from archive '%s' (member "
                    "prefix=%r)",
                    archive.name,
                    cand,
                )
                return "zip", archive, cand

    logger.warning(
        "LLaVA dataset: could not locate images on disk under '%s' or in a "
        "sibling .zip; samples whose image cannot be opened will be skipped.",
        image_dir,
    )
    return "fs", image_dir, fs_prefix


def _llava_image_ref(mode: str, base: Path, prefix: str, image_field) -> str:
    """Encode an image reference the loader's `_open_image` understands: an
    absolute filesystem path, or ``zipimg::<archive>::<member>`` for zip mode."""
    if not image_field:
        return ""
    image_field = str(image_field)
    if mode == "zip":
        return f"zipimg::{base}::{prefix}{image_field}"
    if Path(image_field).is_absolute():
        return image_field
    return str(base / (prefix + image_field))


def _load_llava_conversation_dataset(json_path: Path, records=None) -> Dataset:
    if records is None:
        with open(json_path, "r") as f:
            records = json.load(f)
    if not _looks_like_llava(records):
        raise ValueError(f"'{json_path}' is not a LLaVA conversation JSON.")
    root = json_path.parent
    image_dir = _find_llava_image_dir(root)
    mode, base, prefix = _resolve_llava_image_source(root, image_dir, records)
    rows = []
    for r in records:
        if not isinstance(r, dict):
            continue
        conv = r.get("conversations") or r.get("conversation")
        if not conv:
            continue
        rows.append(
            {
                "conversations": [
                    {"from": str(t.get("from", "")), "value": str(t.get("value", ""))}
                    for t in conv
                    if isinstance(t, dict)
                ],
                "image": _llava_image_ref(mode, base, prefix, r.get("image")),
            }
        )
    logger.info(
        "LLaVA dataset: loaded %d conversations from '%s' (image source=%s '%s', "
        "member prefix=%r)",
        len(rows),
        json_path.name,
        mode,
        base,
        prefix,
    )
    return Dataset.from_list(rows)


def load_custom_vlm_dataset(
    dataset_path: Path,
    *,
    train_split: str,
    val_split: str,
    seed: int,
) -> tuple[Dataset, Dataset, str, str | None]:
    llava_json = _select_llava_json(dataset_path)
    if llava_json is not None:
        try:
            with open(llava_json, "r") as f:
                head = json.load(f)
        except Exception:  # pragma: no cover - not a JSON we can read
            head = None
        if _looks_like_llava(head):
            dataset = _load_llava_conversation_dataset(llava_json, records=head)
            train_data, val_data = _prepare_vlm_train_val_splits(
                dataset, train_split, val_split, seed
            )
            # caption_col=None -> the per-sample builder reads `conversations`.
            return train_data, val_data, "image", None

    if dataset_path.is_file():
        dataset = _load_tabular_vlm_dataset(dataset_path, train_split)
        root = dataset_path.parent
    else:
        metadata_pairs = [
            ("metadata.jsonl", "validation.jsonl"),
        ]
        dataset = None
        root = dataset_path
        for train_name, val_name in metadata_pairs:
            train_file = dataset_path / train_name
            if not train_file.exists():
                continue
            val_file = dataset_path / val_name
            if val_file.exists():
                dataset = load_dataset(
                    "json",
                    data_files={
                        train_split: str(train_file),
                        val_split: str(val_file),
                    },
                )
            else:
                dataset = _load_tabular_vlm_dataset(train_file, train_split)
            break
        if dataset is None:
            try:
                dataset = load_from_disk(str(dataset_path))
            except Exception as exc:  # pragma: no cover - error path
                raise ValueError(
                    f"Local dataset path '{dataset_path}' is not a valid dataset. "
                    "Expected one of the following:\n"
                    "- metadata.jsonl (+ optional validation.jsonl)\n"
                    "- a HuggingFace dataset saved via save_to_disk()"
                ) from exc

    cols = set(_column_names(dataset))
    if "messages" in cols and ("images" in cols or "image" in cols):
        image_col = "images" if "images" in cols else "image"
        train_data, val_data = _prepare_vlm_train_val_splits(
            dataset, train_split, val_split, seed
        )
        return train_data, val_data, image_col, None

    image_col = resolve_image_column(dataset)
    caption_col = resolve_column_name(
        dataset,
        "caption",
        CAPTION_COLUMN_ALIASES,
        "caption",
        allow_fallback_string=True,
        exclude={image_col},
    )
    if caption_col is None:
        raise ValueError(
            "Local VLM dataset must provide a caption/text column. "
            "Expected 'caption' (or alias 'text')."
        )

    dataset = _resolve_relative_image_paths(dataset, image_col, root)
    dataset = _cast_image_column(dataset, image_col)

    train_data, val_data = _prepare_vlm_train_val_splits(
        dataset, train_split, val_split, seed
    )

    return train_data, val_data, image_col, caption_col


def _prepare_vlm_train_val_splits(
    dataset: Dataset | DatasetDict,
    train_split: str,
    val_split: str,
    seed: int,
) -> tuple[Dataset, Dataset]:
    if isinstance(dataset, DatasetDict):
        train_data = dataset.get(train_split) or dataset.get("train")
        if train_data is None:
            train_data = next(iter(dataset.values()))
        val_data = (
            dataset.get(val_split)
            or dataset.get("validation")
            or dataset.get("val")
            or dataset.get("test")
        )
        if val_data is None:
            if len(train_data) > 1:
                split = train_data.train_test_split(test_size=0.1, seed=seed)
                train_data, val_data = split["train"], split["test"]
            else:
                val_data = train_data
    else:
        if len(dataset) > 1:
            split = dataset.train_test_split(test_size=0.1, seed=seed)
            train_data, val_data = split["train"], split["test"]
        else:
            train_data = val_data = dataset
    return train_data, val_data
