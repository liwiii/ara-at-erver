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
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Iterable, Sequence
from urllib.error import URLError
from urllib.request import urlopen

import torch
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import ProcessorMixin

from GenAIQuant.logger import logger
from GenAIQuant.utils.custom_data import (
    load_custom_vlm_dataset,
    resolve_column_name,
    resolve_image_column,
)


def get_vl_dataset(
    processor: ProcessorMixin,
    dataset_name: str,
    train_size: int,
    val_size: int,
    seed: int = 0,
    train_split: str = "train",
    val_split: str = "validation",
    max_length: int | None = None,
) -> tuple[
    list[tuple[dict[str, torch.Tensor], None]],
    list[tuple[dict[str, torch.Tensor], None]],
]:
    """Prepare multimodal calibration data for vision-language models."""

    if dataset_name == "AIMClab-RUC/COCO-CN":
        loader = _CocoCnDataset(processor=processor, max_length=max_length)
        train_batch = loader.prepare_split(
            split=train_split,
            requested_size=train_size,
            seed=seed,
        )
        val_batch = loader.prepare_split(
            split=val_split,
            requested_size=val_size,
            seed=seed,
        )
        return train_batch, val_batch

    resolved_path = Path(dataset_name) if dataset_name else None
    if resolved_path is not None and resolved_path.exists():
        train_dataset, val_dataset, image_column, caption_column = load_custom_vlm_dataset(
            resolved_path,
            train_split=train_split,
            val_split=val_split,
            seed=seed,
        )
    else:
        train_dataset = _load_split(dataset_name, train_split)
        val_dataset = _load_split(dataset_name, val_split)
        image_column, caption_column = _resolve_columns(train_dataset)

    rng = random.Random(seed)
    train_samples = _sample_examples(train_dataset, train_size, rng)
    val_samples = _sample_examples(val_dataset, val_size, rng)

    train_batch = _process_examples(
        processor,
        train_samples,
        train_size,
        max_length,
        image_column=image_column,
        caption_column=caption_column,
    )
    val_batch = _process_examples(
        processor,
        val_samples,
        val_size,
        max_length,
        image_column=image_column,
        caption_column=caption_column,
    )

    return train_batch, val_batch


def iter_vl_dataset(
    processor: ProcessorMixin,
    dataset_name: str,
    train_size: int,
    val_size: int,
    seed: int = 0,
    train_split: str = "train",
    val_split: str = "validation",
    max_length: int | None = None,
) -> tuple[
    Iterable[tuple[dict[str, torch.Tensor], None]],
    Iterable[tuple[dict[str, torch.Tensor], None]],
]:
    if dataset_name == "AIMClab-RUC/COCO-CN":
        loader = _CocoCnDataset(processor=processor, max_length=max_length)

        def train_iter():
            yield from loader.iter_split(
                split=train_split,
                requested_size=train_size,
                seed=seed,
            )

        def val_iter():
            yield from loader.iter_split(
                split=val_split,
                requested_size=val_size,
                seed=seed,
            )

        return train_iter(), val_iter()

    resolved_path = Path(dataset_name) if dataset_name else None
    if resolved_path is not None and resolved_path.exists():
        train_dataset, val_dataset, image_column, caption_column = load_custom_vlm_dataset(
            resolved_path,
            train_split=train_split,
            val_split=val_split,
            seed=seed,
        )
    else:
        train_dataset = _load_split(dataset_name, train_split)
        val_dataset = _load_split(dataset_name, val_split)
        image_column, caption_column = _resolve_columns(train_dataset)

    def _make_iter(dataset: Dataset, requested_size: int):
        rng = random.Random(seed)
        if requested_size >= len(dataset):
            indices = list(range(len(dataset)))
            rng.shuffle(indices)
        else:
            indices = rng.sample(range(len(dataset)), requested_size)

        def _raw_samples():
            for idx in indices:
                yield dataset[int(idx)]

        yield from _iter_processed_examples(
            processor=processor,
            samples=_raw_samples(),
            expected=requested_size,
            max_length=max_length,
            image_column=image_column,
            caption_column=caption_column,
        )

    return _make_iter(train_dataset, train_size), _make_iter(val_dataset, val_size)


def _load_split(dataset_name: str, split: str) -> Dataset:
    try:
        return load_dataset(dataset_name, split=split)  # type: ignore[arg-type]
    except ValueError:
        logger.warning(
            "Split '%s' not found for %s. Falling back to 'val'.", split, dataset_name
        )
        return load_dataset(dataset_name, split="val")  # type: ignore[arg-type]


def _resolve_columns(dataset: Dataset) -> tuple[str, str | None]:

    columns = set(getattr(dataset, "column_names", []) or [])
    if "messages" in columns and "images" in columns:
        return "images", None
    image_column = resolve_image_column(dataset)
    caption_column = resolve_column_name(
        dataset,
        "caption",
        "caption",
        required=False,
        allow_fallback_string=False,
        exclude={image_column},
    )
    return image_column, caption_column


def _sample_examples(
    dataset: Dataset, target_size: int, rng: random.Random
) -> Sequence[dict]:
    if target_size >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = rng.sample(range(len(dataset)), target_size)
    return [dataset[int(idx)] for idx in indices]


def _process_examples(
    processor: ProcessorMixin,
    samples: Iterable[dict],
    expected: int,
    max_length: int | None,
    *,
    image_column: str,
    caption_column: str | None,
) -> list[tuple[dict[str, torch.Tensor], None]]:
    return list(
        _iter_processed_examples(
            processor=processor,
            samples=samples,
            expected=expected,
            max_length=max_length,
            image_column=image_column,
            caption_column=caption_column,
        )
    )


IGNORE_INDEX = -100

_CAPTION_INSTRUCTION = "Describe this image in detail."

_IMAGE_PLACEHOLDER_TOKEN_NAMES = (
    "<|image_pad|>",
    "<|video_pad|>",
    "<image>",
    "<video>",
    "<img>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
)


def _image_placeholder_token_ids(processor: ProcessorMixin) -> set[int]:
    """All image/vision placeholder token ids the model never *predicts*.

    These positions are filled in-place by image embeddings, so supervising
    them with CE adds pure noise; we mask them in the labels.
    """
    ids: set[int] = set()
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        return ids
    for name in _IMAGE_PLACEHOLDER_TOKEN_NAMES:
        tid = tok.convert_tokens_to_ids(name)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    for token in getattr(tok, "additional_special_tokens", []) or []:
        lname = str(token).lower()
        if any(n in lname for n in ("image", "vision", "video", "img")):
            tid = tok.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
    return ids


_ZIP_HANDLE_CACHE: dict = {}


def _open_image_from_zip(archive: str, member: str):
    import zipfile
    from io import BytesIO

    zf = _ZIP_HANDLE_CACHE.get(archive)
    if zf is None:
        try:
            zf = zipfile.ZipFile(archive)
        except Exception as exc:  # pragma: no cover - unreadable archive
            logger.debug("VL: cannot open archive '%s': %s", archive, exc)
            return None
        _ZIP_HANDLE_CACHE[archive] = zf
    try:
        with zf.open(member) as fp:
            data = fp.read()
        with Image.open(BytesIO(data)) as im:
            return im.convert("RGB")
    except Exception as exc:  # pragma: no cover - missing/corrupt member
        logger.debug("VL: failed to read '%s' from '%s': %s", member, archive, exc)
        return None


def _open_image(ref):
    """Best-effort load of an image reference: PIL image, filesystem path,
    raw bytes, ``{path|bytes}`` dict, or a ``zipimg::<archive>::<member>`` ref
    (un-extracted COCO ``train2014.zip``)."""
    if ref is None:
        return None
    if isinstance(ref, Image.Image):
        return ref.convert("RGB")
    if isinstance(ref, str) and ref.startswith("zipimg::"):
        parts = ref.split("::", 2)
        if len(parts) == 3:
            return _open_image_from_zip(parts[1], parts[2])
        return None
    if isinstance(ref, dict):
        ref = ref.get("path") or ref.get("bytes")
    if isinstance(ref, (bytes, bytearray)):
        from io import BytesIO

        try:
            with Image.open(BytesIO(ref)) as im:
                return im.convert("RGB")
        except Exception:  # pragma: no cover
            return None
    if isinstance(ref, str) and ref:
        try:
            with Image.open(ref) as im:
                return im.convert("RGB")
        except Exception as exc:  # pragma: no cover - missing/corrupt image
            logger.debug("VL: failed to open image '%s': %s", ref, exc)
            return None
    return None


def _messages_from_llava_conversation(
    conversation, image_ref
) -> tuple[list[dict] | None, list]:
    """Convert a native LLaVA ``conversations`` list (turns of
    ``{"from": "human"|"gpt", "value": "...<image>..."}``) into messages with a
    real assistant turn. The single image is attached to the first turn that
    references ``<image>`` (or, failing that, the first user turn)."""
    image = _open_image(image_ref)
    messages: list[dict] = []
    image_attached = False
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        frm = str(turn.get("from", "")).lower()
        role = "assistant" if frm in ("gpt", "assistant", "bot") else "user"
        raw = turn.get("value") or ""
        has_img = "<image>" in raw
        text = raw.replace("<image>", " ").strip()
        content = []
        if has_img and image is not None and not image_attached:
            content.append({"type": "image", "image": image})
            image_attached = True
        if text:
            content.append({"type": "text", "text": text})
        if content:
            messages.append({"role": role, "content": content})
    if image is not None and not image_attached:
        for m in messages:
            if m["role"] == "user":
                m["content"].insert(0, {"type": "image", "image": image})
                image_attached = True
                break
    if not messages:
        return None, []
    return messages, ([image] if image is not None else [])


def _messages_for_sample(
    sample: dict,
    image_column: str,
    caption_column: str | None,
) -> tuple[list[dict] | None, list]:
    
    conversation = sample.get("conversations") or sample.get("conversation")
    if isinstance(conversation, (list, tuple)) and conversation:
        return _messages_from_llava_conversation(
            conversation, sample.get("image") or sample.get(image_column)
        )

    if isinstance(sample.get("messages"), (list, tuple)) and sample.get("images") is not None:
        imgs = list(sample.get("images") or [])
        messages: list[dict] = []
        for turn in sample["messages"]:
            content = []
            for item in turn.get("content", []) or []:
                itype = item.get("type")
                if itype == "text" and item.get("text") is not None:
                    content.append({"type": "text", "text": item["text"]})
                elif itype == "image":
                    idx = item.get("index", 0) or 0
                    if 0 <= idx < len(imgs):
                        content.append({"type": "image", "image": imgs[idx]})
            if content:
                messages.append({"role": turn.get("role", "user"), "content": content})
        if messages:
            return messages, imgs
        return None, []

    image = sample.get(image_column)
    if isinstance(image, (list, tuple)) and image:
        image = image[0]
    caption = _normalize_caption_value(
        sample.get(caption_column, "") if caption_column else ""
    )
    if image is None or not caption.strip():
        return None, []
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": _CAPTION_INSTRUCTION},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": caption.strip()}]},
    ]
    return messages, [image]


def _build_supervised_labels(
    processor: ProcessorMixin,
    messages: list[dict],
    images: list,
    input_ids: torch.Tensor,
    max_length: int | None,
) -> torch.Tensor | None:
   
    if not messages or messages[-1].get("role") != "assistant":
        return None
    try:
        prompt_text = processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        call = {"text": prompt_text, "images": images or None,
                "padding": True, "return_tensors": "pt"}
        if max_length is not None:
            call.update({"truncation": True, "max_length": max_length})
        prompt_len = int(processor(**call)["input_ids"].shape[-1])
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("VL labels: prompt render failed (%s); skipping labels", exc)
        return None

    labels = input_ids.clone()
    seq_len = labels.shape[-1]
    prompt_len = max(0, min(prompt_len, seq_len))
    labels[..., :prompt_len] = IGNORE_INDEX
    tok = getattr(processor, "tokenizer", None)
    pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
    if pad_id is not None:
        labels[labels == pad_id] = IGNORE_INDEX
    for tid in _image_placeholder_token_ids(processor):
        labels[labels == tid] = IGNORE_INDEX
    if bool((labels != IGNORE_INDEX).any()):
        return labels
    # Nothing left to supervise (e.g. truncated away) -> let stage fall back.
    return None


def _process_conversation(
    processor: ProcessorMixin,
    messages: list[dict],
    images: list,
    max_length: int | None,
) -> dict[str, torch.Tensor] | None:
    """Tokenise the full conversation (assistant content INCLUDED) and attach
    supervised ``labels``. Returns the processor tensors plus ``labels``."""
    try:
        full_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Skipping sample: chat template failed: %s", exc)
        return None

    call_kwargs = {
        "text": full_text,
        "images": images or None,
        "padding": True,
        "return_tensors": "pt",
    }
    if max_length is not None:
        call_kwargs.update({"truncation": True, "max_length": max_length})
    labels_max_length = max_length
    try:
        inputs = processor(**call_kwargs)
    except Exception as exc:  # pragma: no cover - defensive logging for bad samples
        if max_length is not None and "Mismatch in `image` token count" in str(exc):
            # Truncation split the image placeholders apart from pixel_values;
            # retry untruncated and let the length guard below drop it if needed.
            fallback = dict(call_kwargs)
            fallback.pop("truncation", None)
            fallback.pop("max_length", None)
            try:
                inputs = processor(**fallback)
            except Exception as retry_exc:  # pragma: no cover
                logger.warning("Skipping sample due to processor failure: %s", retry_exc)
                return None
            labels_max_length = None  # labels must match the un-truncated input
        else:
            logger.warning("Skipping sample due to processor failure: %s", exc)
            return None

    cleaned = {
        key: value.detach().clone()
        for key, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }
    if "input_ids" not in cleaned:
        return None
    if max_length is not None and cleaned["input_ids"].shape[-1] > max_length:
        return None
    labels = _build_supervised_labels(
        processor, messages, images, cleaned["input_ids"], labels_max_length
    )
    if labels is not None:
        cleaned["labels"] = labels
    return cleaned


def _iter_processed_examples(
    processor: ProcessorMixin,
    samples: Iterable[dict],
    expected: int,
    max_length: int | None,
    *,
    image_column: str,
    caption_column: str | None,
) -> Iterable[tuple[dict[str, torch.Tensor], None]]:
    processed_count = 0
    logged_schema = False
    for sample in samples:
        messages, images = _messages_for_sample(sample, image_column, caption_column)
        if not logged_schema:
            if isinstance(sample.get("conversations") or sample.get("conversation"), (list, tuple)):
                kind = "native LLaVA (conversations + image)"
            elif isinstance(sample.get("messages"), (list, tuple)):
                kind = "llava-instruct (messages + images)"
            else:
                kind = f"caption column '{caption_column}'"
            logger.info("VL dataset: building supervised conversations from %s.", kind)
            logged_schema = True
        if not messages:
            continue
        cleaned = _process_conversation(processor, messages, images, max_length)
        if cleaned is None:
            continue
        yield (cleaned, None)
        processed_count += 1
        if processed_count == expected:
            break

    if processed_count < expected:
        logger.warning(
            "Requested %d samples but only obtained %d after filtering.",
            expected,
            processed_count,
        )


def _normalize_caption_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item
        return ""
    if isinstance(value, str):
        return value
    return str(value)


class _CocoCnDataset:
    """Helper to prepare AIMClab-RUC/COCO-CN samples backed by MS-COCO images."""

    _REPO_ID = "AIMClab-RUC/COCO-CN"
    _ARCHIVE = "coco-cn-version1805v1.1.tar.gz"
    _ROOT = "coco-cn-version1805v1.1"
    _CAPTION_FILES = (
        f"{_ROOT}/imageid.human-written-caption.txt",
        f"{_ROOT}/imageid.manually-translated-caption.txt",
    )
    _SPLIT_FILES = {
        "train": f"{_ROOT}/coco-cn_train.txt",
        "val": f"{_ROOT}/coco-cn_val.txt",
        "test": f"{_ROOT}/coco-cn_test.txt",
    }
    _IMAGE_BASE = "https://images.cocodataset.org"

    def __init__(self, processor: ProcessorMixin, max_length: int | None):
        self._processor = processor
        self._max_length = max_length
        self._split_ids: dict[str, list[str]] = {}
        self._captions: dict[str, list[str]] = {}
        self._load_metadata()

    def prepare_split(
        self,
        *,
        split: str,
        requested_size: int,
        seed: int,
    ) -> list[tuple[dict[str, torch.Tensor], None]]:
        """Load and process a COCO-CN split."""
        return list(
            self.iter_split(split=split, requested_size=requested_size, seed=seed)
        )

    def iter_split(
        self,
        *,
        split: str,
        requested_size: int,
        seed: int,
    ) -> Iterable[tuple[dict[str, torch.Tensor], None]]:
        normalized = self._normalize_split(split)
        available_ids = self._split_ids.get(normalized, [])
        if not available_ids:
            logger.warning(
                "COCO-CN split '%s' is empty. Requested %d samples.",
                split,
                requested_size,
            )
            return []

        rng = random.Random(seed)
        if requested_size >= len(available_ids):
            chosen_ids = available_ids.copy()
            rng.shuffle(chosen_ids)
        else:
            chosen_ids = rng.sample(available_ids, requested_size)

        raw_samples = self._build_samples(chosen_ids, expected=requested_size)

        return _iter_processed_examples(
            processor=self._processor,
            samples=raw_samples,
            expected=requested_size,
            max_length=self._max_length,
            image_column="image",
            caption_column="caption",
        )

    def _build_samples(self, image_ids: list[str], *, expected: int) -> Iterable[dict]:
        for image_id in image_ids:
            base_id = self._base_image_id(image_id)
            caption = self._pick_caption(image_id)
            if caption is None:
                continue
            image = self._fetch_image(base_id)
            if image is None:
                continue
            yield {
                "image": image,
                "caption": caption,
            }
            if expected and expected > 0:
                expected -= 1
                if expected == 0:
                    break

    def _pick_caption(self, image_id: str) -> str | None:
        captions = self._captions.get(image_id)
        if not captions:
            return None
        return captions[0]

    def _load_metadata(self):
        archive_path = hf_hub_download(
            repo_id=self._REPO_ID,
            filename=self._ARCHIVE,
            repo_type="dataset",
        )
        with tarfile.open(archive_path, "r:gz") as tar:
            self._captions = self._load_captions(tar)
            self._split_ids = self._load_split_ids(tar)

    def _load_captions(self, tar: tarfile.TarFile) -> dict[str, list[str]]:
        captions: dict[str, list[str]] = {}
        for file_name in self._CAPTION_FILES:
            try:
                member = tar.getmember(file_name)
            except KeyError:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            for raw in data:
                line = raw.decode("utf-8").strip()
                if not line or "\t" not in line:
                    continue
                key, text = line.split("\t", 1)
                base_id = key.split("#", 1)[0]
                text = text.strip()
                if not text:
                    continue
                captions.setdefault(base_id, []).append(text)
        return captions

    def _load_split_ids(self, tar: tarfile.TarFile) -> dict[str, list[str]]:
        splits: dict[str, list[str]] = {name: [] for name in self._SPLIT_FILES}
        for split_name, file_name in self._SPLIT_FILES.items():
            try:
                member = tar.getmember(file_name)
            except KeyError:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            ids = [line.decode("utf-8").strip() for line in data]
            ids = [line for line in ids if line]
            splits[split_name] = ids
        return splits

    def _normalize_split(self, split: str) -> str:
        lowered = (split or "").lower()
        if lowered in {"validation", "val"}:
            return "val"
        if lowered in {"test", "testing"}:
            return "test"
        return "train"

    @staticmethod
    def _base_image_id(image_id: str) -> str:
        return image_id.split("#", 1)[0] if "#" in image_id else image_id

    def _fetch_image(self, base_id: str) -> Image.Image | None:
        import ssl
        from urllib.request import urlopen
       
        filename = f"{base_id}.jpg"
        parts = base_id.split("_")
        if len(parts) < 3:
            return None
        split_folder = parts[1].lower()
        url = f"{self._IMAGE_BASE}/{split_folder}/{filename}"
        try:
            # Create SSL context that doesn't verify certificates
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
           
            with urlopen(url, context=ssl_context) as response:
                payload = response.read()
        except URLError as exc:  # pragma: no cover - network failures
            logger.warning("COCO-CN: failed to fetch %s: %s", url, exc)
            return None
        try:
            with Image.open(BytesIO(payload)) as img:
                return img.convert("RGB")
        except Exception as exc:  # pragma: no cover - corrupted payload handling
            logger.warning("COCO-CN: failed to decode %s: %s", url, exc)
            return None
