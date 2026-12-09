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

"""This Module contains modifying modeling files for various hugging face models

Each file is named `modeling_[model type].py` and is sources directly from hugging
face transformers. Each modeling_ file is modified to allow for adding QDQ hooks on
activations

All source files picked from hugging face version

This allows us to simulate both activation and weight quantization to get an accurate
picture of quantized model inference

The files in this module are only meant for evaluation purposes
"""

from .modeling_gemma3 import Gemma3ForConditionalGeneration, Gemma3ForCausalLM
from .modeling_llama import LlamaForCausalLM
from .modeling_qwen2 import Qwen2ForCausalLM
from .modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from .modeling_qwen3 import Qwen3ForCausalLM
from .modeling_qwen3_vl import Qwen3VLForConditionalGeneration

QDQ_MODEL_TYPE_MAPPING = {
    "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
    "qwen2_5_vl_text": Qwen2_5_VLForConditionalGeneration,
    "llama": LlamaForCausalLM,
    "qwen2": Qwen2ForCausalLM,
    "qwen3": Qwen3ForCausalLM,
    "qwen3_vl": Qwen3VLForConditionalGeneration,
    "qwen3_vl_text": Qwen3VLForConditionalGeneration,
    "gemma3": Gemma3ForConditionalGeneration,
    "gemma3_text": Gemma3ForCausalLM,
}

__all__ = [
    "QDQ_MODEL_TYPE_MAPPING",
    "Gemma3ForConditionalGeneration",
    "LlamaForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3ForCausalLM",
    "Qwen3VLForConditionalGeneration",
]