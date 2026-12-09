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

from transformers import Gemma3ForConditionalGeneration, Gemma3ForCausalLM

from ..utils import ModelType
from .meta import ArchitectureMeta

# Text-only Gemma3 (1B-IT) - uses Gemma3TextModel
gemma3_text_meta = ArchitectureMeta(
    architecture_class=Gemma3ForCausalLM,
    model_type=ModelType.LLM,
    base_modules=["model.embed_tokens, model.norm"],
    layers="model.layers",
    embedding="model.embed_tokens",
    lm_head="lm_head",
    rope="model.rotary_emb",
    model_norm="model.norm",
    layers_modules=[
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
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
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "lm_head",
        ],
        "rotate_inverse": ["self_attn.o_proj", "mlp.down_proj"],
    },
    online_rotations={
        "rotate_v": ["self_attn.v_proj"],
        "rotate_output": ["self_attn.o_proj", "mlp.down_proj"],
    },
    layernorm_fuses={
        "model.layers.#": {
            "pre_feedforward_layernorm": ["mlp.up_proj", "mlp.gate_proj"],
            "post_feedforward_layernorm": ["mlp.down_proj"],
            "input_layernorm": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ],
            "post_attention_layernorm": ["self_attn.o_proj"],
        },
        "model.norm": ["lm_head"],
    },
)


gemma3_meta = ArchitectureMeta(
    architecture_class=Gemma3ForConditionalGeneration,
    model_type=ModelType.VLM,
    base_modules=["model.embed_tokens, model.norm"],
    layers="model.language_model.layers",
    embedding="model.language_model.embed_tokens",
    lm_head="lm_head",
    rope="model.language_model.rotary_emb",
    model_norm="model.language_model.norm",
    layers_modules=[
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ["self_attn.o_proj"],
        [
            "mlp.gate_proj",
            "mlp.up_proj",
        ],
        ["mlp.down_proj"],
    ],
    offline_rotations={
        "rotate_forward": [
            "model.language_model.embed_tokens",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "lm_head",
        ],
        "rotate_inverse": ["self_attn.o_proj", "mlp.down_proj"],
    },
    online_rotations={
        "rotate_v": ["self_attn.v_proj"],
        "rotate_output": ["self_attn.o_proj", "mlp.down_proj"],
    },
    layernorm_fuses={
        "model.language_model.layers.#": {
            "pre_feedforward_layernorm": ["mlp.up_proj", "mlp.gate_proj"],
            "post_feedforward_layernorm": ["mlp.down_proj"],
            "input_layernorm": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ],
            "post_attention_layernorm": ["self_attn.o_proj"],
        },
        "model.vision_tower.vision_model.encoder.layers.#": {
            "layer_norm2": ["mlp.fc1"],
            "layer_norm1": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ],
        },
        "model.language_model.norm": ["lm_head"],
    },
    vision_layers="model.vision_tower.vision_model.encoder.layers",
    vision_layers_modules=[
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ["self_attn.out_proj"],
        [
            "mlp.fc2",
        ],
        ["mlp.fc2"],
    ],
    vision_model_name="vision_tower.vision_model",
)
