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

from transformers import Qwen2ForCausalLM

from ..utils import ModelType
from .meta import ArchitectureMeta

qwen2_meta = ArchitectureMeta(
    architecture_class=Qwen2ForCausalLM,
    model_type=ModelType.LLM,
    base_modules=["model.embed_tokens, model.norm"],
    layers="model.layers",
    embedding="model.embed_tokens",
    lm_head="lm_head",
    rope="model.rotary_emb",
    model_norm="model.norm",
    layers_modules=[
        ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
        ["self_attn.o_proj"],
        [
            "mlp.gate_proj",
            "mlp.up_proj",
        ],
        ["mlp.down_proj"],
    ],
    offline_rotations={
        "rotate_forward": [
            "model.embed_tokens",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "lm_head",
        ],
        "rotate_inverse": [
            "self_attn.o_proj",
            "mlp.down_proj",
        ],
    },
    online_rotations={
        "rotate_v": ["self_attn.v_proj"],
        "rotate_output": ["self_attn.o_proj", "mlp.down_proj"],
    },
    layernorm_fuses={
        "model.layers.#": {
            "post_attention_layernorm": ["mlp.up_proj", "mlp.gate_proj"],
            "input_layernorm": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ],
        },
        "model.norm": ["lm_head"],
    },
    language_model_name="language_model",
)
