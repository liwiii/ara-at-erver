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

from typing import TYPE_CHECKING, Any

from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

from GenAIQuant.logger import logger
from GenAIQuant.utils.distributed import (
    all_gather_object,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
)

from .base import EvaluationAPI

if TYPE_CHECKING:
    from pathlib import Path

    from transformers.modeling_utils import PreTrainedModel
    from transformers.processing_utils import ProcessorMixin

_VLM_PROMPTS = [
    "Describe what is happening in this image.",
    "List three objects visible in the image.",
    "Where is the person (or main subject) located within the image?",
    "What colors are most noticeable?",
    "Is the scene indoors or outdoors?",
    "Is there any text in the image? If yes, what does it say?",
]

# Public aliases so other modules (e.g. observatory's activation analyzer)
# can drive the model with the exact same workload as the sanity_check eval
# -> keeps the two paths in sync, no copy-paste duplication.
VLM_PROMPTS = _VLM_PROMPTS
VLM_IMAGE_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"

_IMAGE_URL = VLM_IMAGE_URL

_LLM_PROMPTS: list[str] = [
    "Count numbers from 1 to 50.",
    "What is 17 multiplied by 23?",
    "If Sara has 5 apples and gives 2 to Amir, how many does she have left?",
    "Summarize this sentence in one line: 'The cat slept on the warm windowsill during the storm.'",
    "A train leaves at 3 PM and arrives at 5:30 PM. How long is the journey?",
    "Convert the following into minutes: 2 hours and 45 minutes.",
    "List the steps for boiling an egg.",
    "My name for this prompt is Liora. What is my name?",
    "I will tell you a code: K93-LM. Repeat it back to me after giving one unrelated fact about birds.",
    "Which number is larger: 0.5 or 0.05?",
    "If all bloops are razzles and some razzles are flims, can we conclude that some bloops are flims? Explain briefly.",
    "Write a Python function that returns the square of a number.",
    "Fix this code: for i in range(5) print(i)",
    "Who is the current president of the United States? If uncertain, state that you are uncertain.",
    "Give a definition of quantization-aware training without mentioning any specific papers.",
    "Output a numbered list of three ways to improve model inference speed.",
    "Write a two-sentence paragraph about renewable energy.",
]

_GENERATION_KWARGS = {"max_new_tokens": 1024}


class SanityCheck(EvaluationAPI):
    _json_file_name = "sanity_check.json"

    def __init__(
        self,
        enable_thinking: bool = True,
        think_end_token: str = "</think>",
        image_source: str | None = None,
    ):
        """
        Initialization of the Sanity Check class

        Args:
            enable_thinking: When True, passes enable_thinking=True to
                apply_chat_template (Qwen3 thinking mode) and parses the
                thinking block separately in the output. Applies to both the
                LLM and the VLM path. Defaults to True to follow the
                chat_template's own default (principle of least surprise).
                It is safe for non-thinking models: their tokenizers do not
                contain ``think_end_token``, so token resolution returns None
                and the output is reported verbatim (see
                :meth:`_resolve_think_end_token_id`).
            think_end_token: The string token that marks the end of the
                thinking block (e.g. ``</think>``). Its token ID is resolved
                from the tokenizer at evaluation time.
            image_source: Image for the VLM path -> a local file path or an
                HTTP(S) URL. When None, the bundled Qwen-VL demo URL
                (:data:`VLM_IMAGE_URL`) is used. An unreachable source falls
                back to a synthetic image so the check never hard-fails on a
                flaky network or air-gapped host.
        """

        super().__init__({})
        self.enable_thinking = enable_thinking
        self.think_end_token = think_end_token
        self.image_source = image_source or _IMAGE_URL

    def _resolve_think_end_token_id(self, tokenizer: Any) -> int | None:
        """Resolve the think-end token ID from a tokenizer.

        Uses ``convert_tokens_to_ids`` which returns the token's id only when
        ``think_end_token`` exists in the vocabulary as a single token, and
        ``None`` otherwise. This restricts thinking parsing to "thinking
        native" tokenizers: a non-thinking model (e.g. Qwen2.5) does not
        contain ``</think>`` as a token, so this returns None and the output
        is reported verbatim. (Encoding the string instead would tokenize it
        into pieces and wrongly use the last piece as the marker -- e.g. for
        Qwen2.5 ``</think>`` encodes to ``[522, 26865, 29]`` whose last id is
        ``>``.)

        Callers should only invoke this when ``enable_thinking`` is set.
        ``tokenizer`` may be a tokenizer or a processor's inner tokenizer
        (for the VLM path, pass ``processor.tokenizer``).
        """
        token_id = tokenizer.convert_tokens_to_ids(self.think_end_token)
        if token_id is not None:
            logger.info(
                f"Thinking mode ON  ->  think_end_token='{self.think_end_token}' "
                f"(token id {token_id})"
            )
        else:
            logger.warning(
                f"Could not resolve token id for '{self.think_end_token}'. "
                "Thinking output will not be parsed."
            )
        return token_id

    def evaluate_vlm(
        self,
        model: PreTrainedModel,
        processor: ProcessorMixin,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        results = {}
        distributed = is_distributed()
        rank = get_rank() if distributed else 0
        world_size = get_world_size() if distributed else 1
        # Shard prompts across ranks to reduce wall-clock time.
        prompts = _VLM_PROMPTS
        if distributed and world_size > 1:
            prompts = _VLM_PROMPTS[rank::world_size]

        data_device = next(model.parameters()).device

        # Resolve the image once (same image for every prompt). Robust to an
        # unreachable URL: falls back to a synthetic image instead of
        # hard-failing the whole VLM sanity check.
        image, image_label = self._load_image(self.image_source)

        # Thinking-mode token id comes from the processor's inner tokenizer.
        # Only resolved when thinking mode is on; otherwise left as None.
        tokenizer = getattr(processor, "tokenizer", processor)
        think_end_token_id = (
            self._resolve_think_end_token_id(tokenizer)
            if self.enable_thinking
            else None
        )

        for prompt in tqdm(prompts):  # type: ignore
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "resized_height": 360,
                            "resized_width": 360,
                            "image": image,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

            inputs = inputs.to(device=data_device)
            generated_ids = model.generate(**inputs, **_GENERATION_KWARGS)  # type: ignore

            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            if self.enable_thinking and think_end_token_id is not None:
                thinking_content, response_content = self._parse_thinking_output(
                    generated_ids_trimmed[0].tolist(), processor, think_end_token_id
                )
                results[prompt] = {
                    "thinking": thinking_content,
                    "response": response_content,
                }
            else:
                results[prompt] = processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
        if distributed and world_size > 1:
            # Gather per-rank outputs and merge on rank 0.
            gathered = all_gather_object(results)
            if not is_main_process():
                return {}
            merged: dict[str, Any] = {}
            for partial in gathered:
                merged.update(partial)
            results = merged

        if is_main_process():
            for prompt, output in results.items():
                if prompt == "image":
                    continue
                self._print_result(prompt, output)
            results["image"] = image_label
            if output_dir is not None:
                self._save_results(results, output_dir)
        return results

    def evaluate_llm(
        self,
        model: PreTrainedModel,
        processor: PreTrainedTokenizer | PreTrainedTokenizerFast | ProcessorMixin,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        results = {}
        distributed = is_distributed()
        rank = get_rank() if distributed else 0
        world_size = get_world_size() if distributed else 1
        # Shard prompts across ranks to reduce wall-clock time.
        prompts = _LLM_PROMPTS
        if distributed and world_size > 1:
            prompts = _LLM_PROMPTS[rank::world_size]

        data_device = next(model.parameters()).device

        # Resolve the think-end token ID once so we can split thinking vs
        # response content during generation. Only when thinking mode is on.
        think_end_token_id = (
            self._resolve_think_end_token_id(processor)
            if self.enable_thinking
            else None
        )

        for prompt in tqdm(prompts):  # type: ignore
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]

            inputs = processor.apply_chat_template(
                conversation=messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )

            input_tokens = processor(inputs, return_tensors="pt")
            input_tokens.to(device=data_device)
            outputs = model.generate(**input_tokens, **_GENERATION_KWARGS)  # type: ignore

            # Strip the input tokens so we only decode the generated portion.
            output_ids = outputs[0][len(input_tokens.input_ids[0]) :].tolist()

            if self.enable_thinking and think_end_token_id is not None:
                thinking_content, response_content = self._parse_thinking_output(
                    output_ids, processor, think_end_token_id
                )
                results[prompt] = {
                    "thinking": thinking_content,
                    "response": response_content,
                }
            else:
                generated_text = processor.decode(output_ids, skip_special_tokens=True)
                results[prompt] = generated_text
        if distributed and world_size > 1:
            # Gather per-rank outputs and merge on rank 0.
            gathered = all_gather_object(results)
            if not is_main_process():
                return {}
            merged: dict[str, Any] = {}
            for partial in gathered:
                merged.update(partial)
            results = merged

        if is_main_process():
            for prompt_text, output in results.items():
                self._print_result(prompt_text, output)
            if output_dir is not None:
                self._save_results(results, output_dir)
        return results

    @staticmethod
    def _print_result(prompt: str, output: Any) -> None:
        """Log one prompt + its output, handling the thinking-split dict."""
        lines = ["=" * 50, f"PROMPT: {prompt}"]
        if isinstance(output, dict):
            if output.get("thinking"):
                lines += ["-" * 50, "THINKING:", str(output["thinking"])]
            lines += ["-" * 50, "RESPONSE:", str(output["response"])]
        else:
            lines.append(str(output))
        lines.append("=" * 50)
        logger.info("\n".join(lines))

    @staticmethod
    def _load_image(source: str) -> tuple[Any, str]:
        """Open the VLM sanity-check image from a local path or HTTP(S) URL.

        Falls back to a synthetic image if the source is unreachable, so a
        flaky network or an air-gapped host does not hard-fail the whole VLM
        sanity check.

        Returns:
            ``(image, label)`` where ``image`` is a ``PIL.Image`` and ``label``
            is a JSON-serialisable string naming the image actually used.
        """
        from io import BytesIO

        from PIL import Image

        try:
            if source.startswith(("http://", "https://")):
                import urllib.request

                with urllib.request.urlopen(source, timeout=15) as resp:
                    img = Image.open(BytesIO(resp.read())).convert("RGB")
                logger.info("Sanity check: VLM using image URL %s", source)
                return img, source
            img = Image.open(source).convert("RGB")
            logger.info("Sanity check: VLM using local image %s", source)
            return img, source
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Sanity check: could not load image %r (%s); falling back to a "
                "synthetic 360x360 image. VLM output will not be meaningful.",
                source,
                exc,
            )
            return Image.new("RGB", (360, 360), color=(120, 80, 200)), (
                f"synthetic-fallback ({source})"
            )

    @staticmethod
    def _parse_thinking_output(
        output_ids: list[int],
        processor: PreTrainedTokenizer | PreTrainedTokenizerFast | ProcessorMixin,
        think_end_token_id: int,
    ) -> tuple[str, str]:
        """Split generated token ids into thinking and response content.

        Uses a reverse search (``rindex``) to find the **last** occurrence of
        the ``think_end_token_id`` so that nested or repeated thinking blocks
        are handled correctly.

        Returns:
            A ``(thinking, response)`` tuple of decoded strings.
        """
        try:
            # rindex -> find the last occurrence of the think-end token.
            index = len(output_ids) - output_ids[::-1].index(think_end_token_id)
            thinking_content = processor.decode(
                output_ids[:index], skip_special_tokens=True
            ).strip("\n")
            response_content = processor.decode(
                output_ids[index:], skip_special_tokens=True
            ).strip("\n")
        except ValueError:
            # No think-end token found -> treat entire output as the response.
            thinking_content = ""
            response_content = processor.decode(
                output_ids, skip_special_tokens=True
            ).strip("\n")

        return thinking_content, response_content

    def evaluate(
        self,
        model: PreTrainedModel,
        processor: ProcessorMixin | PreTrainedTokenizer | PreTrainedTokenizerFast,
        output_dir: Path | None,
    ) -> dict[str, dict[str, Any]]:
        if isinstance(processor, (PreTrainedTokenizer, PreTrainedTokenizerFast)):
            results = self.evaluate_llm(model, processor, output_dir)

        elif isinstance(processor, ProcessorMixin):
            results = self.evaluate_vlm(model, processor, output_dir)

        else:
            logger.error(f"Unkown processor type received: {type(processor)}")
            raise ValueError(f"Unknown processor type received {type(processor)}")

        return results
