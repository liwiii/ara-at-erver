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

from transformers import Qwen3VLForConditionalGeneration

from ..utils import ModelType
from .meta import ArchitectureMeta

# Qwen3-VL keeps the Qwen2.5-VL overall topology (separate visual tower, text
# decoder, lm head) but renames a few sub-modules:
#   * vision MLP:    gate/up/down  -> linear_fc1 / linear_fc2 (no SwiGLU gate)
#   * patch merger:  ln_q + mlp.0/mlp.2 -> norm + linear_fc1 / linear_fc2
#   * text attention: adds q_norm / k_norm (Qwen3-style per-head RMSNorm)
# DeepStack visual mergers (`deepstack_merger_list`) share the merger module
# structure (norm/linear_fc1/linear_fc2) and therefore reuse the same fuse and
# rotation rules transparently -> they're matched by suffix on the same names.

qwen3_vl_meta = ArchitectureMeta(
    architecture_class=Qwen3VLForConditionalGeneration,
    model_type=ModelType.VLM,
    base_modules=["model.embed_tokens, model.norm"],
    layers="model.language_model.layers",
    embedding="model.language_model.embed_tokens",
    lm_head="lm_head",
    rope="model.language_model.rotary_emb",
    model_norm="model.language_model.norm",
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
            "model.language_model.embed_tokens",
            "model.visual.patch_embed",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "lm_head",
            "attn.qkv",
            # Qwen3-VL vision MLP is ungated (linear_fc1 -> act -> linear_fc2).
            "mlp.linear_fc1",
            "linear_fc1",
        ],
        "rotate_inverse": [
            "self_attn.o_proj",
            "mlp.down_proj",
            "attn.proj",
            "mlp.linear_fc2",
            "linear_fc2",
        ],
    },
    online_rotations={
        "rotate_v": ["self_attn.v_proj"],
        "rotate_output": ["self_attn.o_proj", "mlp.down_proj"],
    },
    layernorm_fuses={
        # q_norm/k_norm sit between q/k_proj and RoPE in Qwen3-VL; verify this fusion is
        # still valid for the text layers before trusting QDQ accuracy numbers.
        "model.language_model.layers.#": {
            "post_attention_layernorm": ["mlp.up_proj", "mlp.gate_proj"],
            "input_layernorm": [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ],
        },
        "model.visual.blocks.#": {
            "norm1": ["attn.qkv"],
            "norm2": ["mlp.linear_fc1"],
        },
        "model.visual.merger.norm": ["model.visual.merger.linear_fc1"],
        "model.language_model.norm": ["lm_head"],
    },
    vision_layers="model.visual.blocks",
    vision_embedding="model.visual.patch_embed",
    vision_layers_modules=[
        ["attn.qkv"],
        ["attn.proj"],
        ["mlp.linear_fc1"],
        ["mlp.linear_fc2"],
    ],
    language_model_name="language_model",
    vision_model_name="visual",
    vision_merger="model.visual.merger",
    # pos_embed is summed with patch_embed's output into the same residual
    # stream. QuaRot's patch_embed decorator rotates the conv output, so
    # pos_embed must be rotated too or their sum lives in a mixed frame.
    vision_pos_embed="model.visual.pos_embed",
    # Qwen3-VL has 3 deepstack mergers (norm + linear_fc1 + linear_fc2) whose
    # outputs are added to the LLM's residual stream at specific layer
    # indices. Same internal layout as the main merger, so QuaRot can apply
    # the same forward(vision_Q) / inverse(text_Q) rotation pair to each.
    # Without this, the deepstack outputs land in the un-rotated frame and
    # break the LLM's rotated residual stream when added in.
    vision_deepstack_mergers="model.visual.deepstack_merger_list",
)
