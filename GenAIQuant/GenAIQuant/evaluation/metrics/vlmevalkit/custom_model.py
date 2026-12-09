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

from io import BytesIO
from typing import ClassVar

import torch
from qwen_vl_utils import process_vision_info

from GenAIQuant.logger import logger

DEFAULT_GENERATION_KWARGS = {
    "do_sample": False,
    "max_new_tokens": 2048,
    "repetition_penalty": 1.05,
}

DEFAULT_FALLBACK_GENERATION_KWARGS = {
    "do_sample": False,
    "max_new_tokens": 2048,
}

IMAGE_WIDTH = 336
IMAGE_HEIGHT = 336


class BaseModel:
    allowed_types: ClassVar[list[str]] = ["text", "image", "video"]

    def __init__(self):
        self.dump_image_func = None

    def use_custom_prompt(self, dataset):
        return False

    def build_prompt(self, line, dataset):
        raise NotImplementedError

    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    def dump_image(self, line, dataset=None):
        if self.dump_image_func is None:
            raise RuntimeError("VLMEvalKit did not provide a dataset image dumper.")
        return self.dump_image_func(line)

    def check_content(self, msgs):
        if isinstance(msgs, str):
            return "str"
        if isinstance(msgs, dict):
            return "dict"
        if isinstance(msgs, list):
            types = [self.check_content(m) for m in msgs]
            if all(t == "str" for t in types):
                return "liststr"
            if all(t == "dict" for t in types):
                return "listdict"
        return "unknown"

    def preproc_content(self, inputs):
        if self.check_content(inputs) == "str":
            return [{"type": "text", "value": inputs}]
        if self.check_content(inputs) == "dict":
            assert "type" in inputs and "value" in inputs
            return [inputs]
        if self.check_content(inputs) == "liststr":
            return [{"type": "text", "value": s} for s in inputs]
        if self.check_content(inputs) == "listdict":
            for item in inputs:
                assert "type" in item and "value" in item
            return inputs
        return None

    def generate(self, message, dataset=None):
        assert self.check_content(message) in ["str", "dict", "liststr", "listdict"]
        message = self.preproc_content(message)
        assert message is not None and self.check_content(message) == "listdict"
        for item in message:
            assert item["type"] in self.allowed_types
        return self.generate_inner(message, dataset)


class CustomVLM(BaseModel):
    """
    Wrapper for a Visual-Language Model (VLM) to handle prompt formatting,
    message preprocessing, and inference generation for both chat-based
    and generic generation templates.

    This class abstracts away preprocessing logic (chat template vs. generation
    template) and provides a unified interface to run inference given text/image
    inputs. It supports:
        - Chat-style prompts (role-based)
        - Image+text generation templates
        - Automatic device and dtype management
        - Safe inference without gradient computation

    Attributes:
        temperature (float): Sampling temperature for generation.
        processor (object): Preprocessing pipeline (e.g., tokenizer, feature extractor).
        model (nn.Module): Pretrained model used for inference.
    """

    def __init__(
        self,
        model,
        processor,
        generation_config=None,
        fallback_generation_config=None,
    ):
        """
        Initialize the CustomVLM wrapper.

        Args:
            model (nn.Module): The pretrained VLM model to wrap.
            processor (object): Preprocessing pipeline for tokenization,
                chat template application, and image handling.
        """
        super().__init__()
        self.processor = processor
        self.model = model
        self.generation_kwargs = {
            **DEFAULT_GENERATION_KWARGS,
            **(generation_config or {}),
        }
        self.fallback_generation_kwargs = {
            **DEFAULT_FALLBACK_GENERATION_KWARGS,
            **(fallback_generation_config or {}),
        }

    def generate_inner(self, message, dataset=None):
        """
        Generate a model response given a multi-modal message.
        A must to have function for custom model to be added in VLMEvalKit.

        Args:
            message (list[dict]): Sequence of message elements, where each element is:
                {
                    "type": "text" | "image",
                    "value": str  # text string or image path/URL
                }
            dataset (optional): Dataset reference for context (unused by default).

        Returns:
            str: The decoded model output string.
        """

        inputs, input_len = self._prepare_model_inputs(message)
        try:
            sequences = self._run_generation(inputs, self.generation_kwargs)
        except Exception as err:
            if not self._is_recoverable_error(err):
                raise
            logger.warning(
                "Primary generation failed with %s; retrying with fallback settings.",
                err,
            )
            torch.cuda.empty_cache()
            fallback_inputs, fallback_input_len = self._prepare_model_inputs(message)
            sequences = self._run_generation(
                fallback_inputs, self.fallback_generation_kwargs
            )
            input_len = fallback_input_len

        generation = sequences[0][input_len:]
        decoded = self.processor.decode(generation, skip_special_tokens=True)
        torch.cuda.empty_cache()
        return decoded

    def _prepare_model_inputs(self, message):
        if self.has_chat_template(self.processor):
            inputs = self.chat_template(message)
        else:
            inputs = self.generation_template(message)

        if hasattr(inputs, "to"):
            inputs = inputs.to(
                device=self._resolve_device(), dtype=self._resolve_dtype()
            )

        plain_inputs = self._clone_structure(dict(inputs))
        return plain_inputs, plain_inputs["input_ids"].shape[-1]

    def _run_generation(self, inputs, generation_kwargs):
        model_kwargs = self._clone_structure(inputs)
        with torch.inference_mode():
            return self.model.generate(**model_kwargs, **generation_kwargs)

    def _clone_structure(self, value):
        if torch.is_tensor(value):
            return value.clone()
        if isinstance(value, dict):
            return {k: self._clone_structure(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._clone_structure(v) for v in value)
        return value

    def _resolve_device(self):
        try:
            return self.model.device
        except AttributeError:
            try:
                return next(self.model.parameters()).device
            except (StopIteration, AttributeError):
                return torch.device("cpu")

    def _resolve_dtype(self):
        try:
            return next(self.model.parameters()).dtype
        except (StopIteration, AttributeError):
            return getattr(self.model, "dtype", torch.float32)

    def _is_recoverable_error(self, err: Exception) -> bool:
        recoverable = (RuntimeError,)
        cuda_error = getattr(torch.cuda, "CudaError", None)
        if cuda_error is not None:
            recoverable = (*recoverable, cuda_error)
        accelerator_error = getattr(torch.cuda, "AcceleratorError", None)
        if accelerator_error is not None:
            recoverable = (*recoverable, accelerator_error)
        return isinstance(err, recoverable)

    def has_chat_template(self, processor) -> bool:
        """
        Check whether the processor contains a chat template.

        Args:
            processor (object): The processor to inspect.

        Returns:
            bool: True if a chat template exists, False otherwise.
        """

        tokenizer = getattr(processor, "tokenizer", None)
        return bool(getattr(tokenizer, "chat_template", None))

    def chat_template(self, message):
        """
        Build input tensors from a message using a chat-style prompt.

        Args:
            message (list[dict]): List of message elements containing
                text and/or image entries.

        Returns:
            dict: Tokenized and tensorized model inputs ready for inference.
        """

        ret = []
        if hasattr(self, "system_prompt") and self.system_prompt is not None:
            ret = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.system_prompt}],
                }
            ]
        content = []

        for m in message:
            if m["type"] == "text":
                content.append({"type": "text", "text": m["value"]})
            elif m["type"] == "image":
                content.append(
                    {
                        "type": "image",
                        "resized_width": IMAGE_WIDTH,
                        "resized_height": IMAGE_HEIGHT,
                        "image": m["value"],
                    }
                )
        ret.append({"role": "user", "content": content})

        inputs = self.processor.apply_chat_template(
            ret,
            add_generation_prompt=True,
            tokenize=False,
            return_dict=True,
            return_tensors="pt",
        )
        image_inputs, video_inputs = process_vision_info(ret)
        inputs = self.processor(
            text=[inputs],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._resolve_device(), dtype=self._resolve_dtype())
        return inputs

    def generation_template(self, message):
        """
        Build input tensors from a message using a generic generation template.

        Args:
            message (list[dict]): List of message elements containing
                text and/or image entries.

        Returns:
            dict: Tokenized and tensorized model inputs ready for inference.
        """

        for m in message:
            if m["type"] == "text":
                prompt = m["value"]
            elif m["type"] == "image":
                url = m["value"]
        prompt = ("<start_of_image> {}").format(prompt)
        image = self.load_image(url)
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(
            self._resolve_device(), dtype=self._resolve_dtype()
        )
        return inputs

    def load_image(self, path_or_url):
        """
        Load an image from a local path or remote URL.

        Args:
            path_or_url (str): Path to the local image file or full URL.

        Returns:
            PIL.Image.Image: Loaded image object.

        Raises:
            requests.exceptions.RequestException: If downloading from a URL fails.
            FileNotFoundError: If the local image file does not exist.
        """

        import requests
        from PIL import Image

        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            response = requests.get(path_or_url)
            response.raise_for_status()
            return Image.open(BytesIO(response.content))
        return Image.open(path_or_url)
