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

from typing import TYPE_CHECKING

import torch
from torch import nn
from tqdm import tqdm

from GenAIQuant.interfaces import RotationMatrices
from GenAIQuant.logger import logger
from GenAIQuant.utils import get_nested_attr

from ..base import OutlierReduction
from ..rotaters import (
    DownProjHook,
    OfflineRotation,
    OnlineRotation,
    OutProjHook,
)
from .qutils import get_rotation_matrix

if TYPE_CHECKING:
    from torch import nn

    from GenAIQuant.config import Config
    from GenAIQuant.interfaces import ModuleInterface
    from GenAIQuant.model_preparer import Model


def handle_qwen_patch_embed(
    model: nn.Module,
    vision_Q: torch.Tensor,
    **kwargs,
):
    """Fold the QuaRot vision rotation directly into ``patch_embed.proj``.

    Qwen-style patch_embed is a Conv3d whose ``kernel_size == stride`` -> each
    patch is independently projected by a per-output-channel linear map. The
    rotation ``Q`` on the conv output-channel axis composes cleanly with the
    conv weight:

        out_rot[i] = Σⱼ Q[j,i] · (Wconv[j,...] ⊛ patch + b[j])
                   = (Σⱼ Q[j,i] · Wconv[j,...]) ⊛ patch + (Q.T @ b)[i]

    Baking ``Q`` into ``proj.weight``/``proj.bias`` removes the runtime
    rotation submodule entirely:
      * no ``patch_embed.rotation.weight`` UNEXPECTED key on eval load,
      * no dtype mismatch between a fixed-dtype rotation Linear and the
        (possibly different-dtype) conv output,
      * the saved checkpoint IS the rotated model -> no eval-time re-install,
      * one fewer GEMM at inference.

    Equivalence holds exactly (modulo dtype) since ``Q`` is orthogonal and the
    conv is patch-wise linear. Idempotency note: this mutates ``proj`` in
    place, so it must run exactly ONCE (at QuaRot time, via ``rotate_embeddings``),
    NOT re-applied at eval -> see ``evaluation.main.register_rotation_hooks``.
    """
    dtype = kwargs.get("dtype", torch.bfloat16)

    patch_embed = get_nested_attr(model, "model.visual.patch_embed")
    proj = getattr(patch_embed, "proj", None)
    if proj is None or not isinstance(proj, nn.Conv3d):
        raise AttributeError(
            "handle_qwen_patch_embed expected patch_embed.proj to be a Conv3d; "
            f"got {type(proj).__name__}"
        )

    Q = vision_Q.to(device=proj.weight.device, dtype=torch.float32)

    # Conv3d weight: (out_channels, in_channels, kT, kH, kW). Bake by
    # left-multiplying Q.T on the out_channels axis.
    w = proj.weight.data.to(torch.float32)
    out_c = w.shape[0]
    w_flat = w.reshape(out_c, -1)
    w_new = (Q.T @ w_flat).reshape_as(w)
    proj.weight.data.copy_(w_new.to(dtype=dtype))

    if proj.bias is not None:
        b = proj.bias.data.to(torch.float32)
        proj.bias.data.copy_((Q.T @ b).to(dtype=dtype))

    logger.info(
        "patch_embed: baked vision rotation into proj.weight%s (out_channels=%d)",
        " and proj.bias" if proj.bias is not None else "",
        out_c,
    )


SPECIAL_EMBEDDING_ROTATION_CASES = {"model.visual.patch_embed": handle_qwen_patch_embed}


class QuaRot(OutlierReduction):
    def __init__(self, config: "Config"):
        super().__init__(config)

        self.online = self.config.online
        self.rotate_mode = self.config.rotate_mode

        self.device = config.device

    def rotate_encoder_decoder(
        self,
        model: Model,
        Q: torch.Tensor,
        name: str,
    ):
        rotate_forward_layers = model.meta.offline_rotations["rotate_forward"]
        rotate_inverse_layers = model.meta.offline_rotations["rotate_inverse"]

        layers = get_nested_attr(model.model, name)
        sub_modules = list(layers.named_modules())

        logger.info(f"Rotating {name}")
        for module_name, module in tqdm(sub_modules, desc=f"Rotating {name}"):  # type: ignore
            if not isinstance(module, nn.Linear):
                continue

            split = module_name.split(".", 1)[-1]

            if split in rotate_forward_layers:
                logger.debug(f"Forward Rotation on `{name}.{module_name}`")
                OfflineRotation.rotate_forward(module, Q)

            elif split in rotate_inverse_layers:
                logger.debug(f"Inverse Rotation on `{name}.{module_name}`")
                OfflineRotation.rotate_inverse(module, Q)

    def rotate_embeddings(self, model: Model, Q: torch.Tensor, name: str):
        if name in SPECIAL_EMBEDDING_ROTATION_CASES:
            special_rotation_function = SPECIAL_EMBEDDING_ROTATION_CASES[name]
            special_rotation_function(
                model.model, Q, dtype=model.model_config.torch_dtype
            )
            return

        layer = get_nested_attr(model.model, name)

        if isinstance(layer, nn.Embedding):
            logger.info(f"Forward Rotation on {name}")
            OfflineRotation.rotate_forward(layer, Q)
            return

    def rotate_lm_head(self, model: Model, Q: torch.Tensor, name: str):
        layer = get_nested_attr(model.model, name)

        if isinstance(layer, nn.Linear):
            logger.info(f"Forward Rotation on {name}")
            OfflineRotation.rotate_forward(layer, Q)

    def rotate_merger(
        self,
        model: Model,
        vision_Q: torch.Tensor | None,
        text_Q: torch.Tensor,
        name: str,
    ):
        merger: nn.Module = get_nested_attr(model.model, name)

        rotate_forward_layers = model.meta.offline_rotations["rotate_forward"]
        rotate_inverse_layers = model.meta.offline_rotations["rotate_inverse"]

        for module_name, module in merger.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            if module_name in rotate_forward_layers and vision_Q is not None:
                logger.info(f"Forward Rotation on {name}.{module_name}")
                OfflineRotation.rotate_forward(module, vision_Q)

            elif module_name in rotate_inverse_layers:
                # rotate last layer based on text_Q to match the text embedding space
                logger.info(f"Inverse Rotation on {name}.{module_name}")
                OfflineRotation.rotate_inverse(module, text_Q)

    def online_rotations(self, model: Model, Q: torch.Tensor):
        if not self.config.online:
            return

        rotate_v_layers = model.meta.online_rotations["rotate_v"]
        rotate_output_layers = model.meta.online_rotations["rotate_output"]

        counter = 0

        hidden_size = model.get_hidden_size()
        num_heads = model.get_num_heads()
        intermediate_size = model.get_intermediate_size()

        layers_name = model.meta.layers
        layers: nn.ModuleList = get_nested_attr(model.model, layers_name)
        sub_modules = list(layers.named_modules())
        for name, module in tqdm(sub_modules, desc="Online Rotations"):  # type: ignore
            if not isinstance(module, nn.Linear):
                continue

            split = name.split(".", 1)[-1]

            if split in rotate_v_layers:
                OnlineRotation.rotate_v(module, hidden_size // num_heads)

            elif split in rotate_output_layers:
                OnlineRotation.rotate_output(module)

                parent_module_name = f"{layers_name}.{name.rsplit('.', 1)[0]}"
                curr_module_name = name.split(".")[-1]
                parent_module = get_nested_attr(model.model, parent_module_name)

                # we have two possible options here:
                #    1. attn.o_proj (last layer of attention)
                #    2. mlp.down_proj (last layer of mlp)
                # We know that when parsing in order, the attn.o_proj will appear
                # before down_proj. Hence, if we're on an even index, then its case 1,
                # else it is case 2. The below code checks this

                if counter % 2 == 0:
                    setattr(
                        parent_module,
                        curr_module_name,
                        OutProjHook(module, hidden_size, num_heads),
                    )
                else:
                    setattr(
                        parent_module,
                        curr_module_name,
                        DownProjHook(module, intermediate_size),
                    )
                counter += 1

    def forward(self, interface: ModuleInterface, **kwargs) -> ModuleInterface:
        model: Model = interface.model

        if interface.rotation_matrices is None:
            interface.rotation_matrices = RotationMatrices()

        # Optionally fold LayerNorm -> RMSNorm on the visual tower (or any
        # configured submodule) before applying rotations. The VLM ViT in
        # Qwen3-VL uses LayerNorm, which does NOT commute with rotations
        # (its mean-centring step breaks the pass-through); this preprocessing
        # rewrites them to RMSNorm so they are safe to rotate. Sets
        # model.layernorm_fused = True, so it must run before the assert.
        pre_cfg = getattr(self.config, "pre_convert_ln_to_rms", None)
        if pre_cfg:
            from ..ln_to_rms import apply_in_place as _ln_to_rms_apply

            _ln_to_rms_apply(interface, pre_cfg)

        assert model.layernorm_fused, (
            "Requires that layer norms need to be folded for rotations"
        )

        text_hidden_size = model.get_hidden_size("text")
        text_Q = get_rotation_matrix(text_hidden_size, self.rotate_mode, "cpu")
        interface.rotation_matrices.text_R1 = text_Q

        self.rotate_encoder_decoder(model, text_Q, model.meta.layers)
        self.rotate_embeddings(model, text_Q, model.meta.embedding)
        self.rotate_lm_head(model, text_Q, model.meta.lm_head)

        self.online_rotations(model, text_Q)

        if model.is_vision_model():
            assert model.meta.vision_layers is not None
            assert model.meta.vision_embedding is not None
            assert model.meta.vision_merger is not None

            vision_hidden_size = model.get_hidden_size("vision")

            vision_Q = None
            if self.config.is_vision_enabled():
                vision_Q = get_rotation_matrix(vision_hidden_size, self.rotate_mode)
                interface.rotation_matrices.vision_R1 = vision_Q
                self.rotate_encoder_decoder(model, vision_Q, model.meta.vision_layers)
                self.rotate_embeddings(model, vision_Q, model.meta.vision_embedding)

                # pos_embed is summed into the same residual stream as
                # patch_embed. If only patch_embed is rotated, the sum is
                # frame-mixed from token zero -> image-conditioned outputs
                # silently degrade while text-only perplexity stays unchanged
                # (text inference never touches the visual tower). Baking
                # vision_Q into the Embedding weight is a pure ``weight @ Q``
                # that survives save_pretrained natively.
                pos_embed_path = getattr(model.meta, "vision_pos_embed", None)
                if pos_embed_path:
                    try:
                        get_nested_attr(model.model, pos_embed_path)
                    except AttributeError:
                        pos_embed_path = None
                if pos_embed_path:
                    logger.info(
                        "Vision pos_embed: applying forward rotation on %s",
                        pos_embed_path,
                    )
                    self.rotate_embeddings(model, vision_Q, pos_embed_path)

            self.rotate_merger(model, vision_Q, text_Q, model.meta.vision_merger)

            # Deepstack mergers: each is a sibling of the main merger with the
            # same internal layout (norm -> linear_fc1 -> act -> linear_fc2).
            # Its INPUT comes from a ViT block (vision_Q frame) and its OUTPUT is
            # added elementwise into the LLM residual stream (text_Q frame).
            # Leaving them un-rotated mixes a vision-frame contribution into the
            # text-frame residual and the LLM rotation no longer cancels through
            # lm_head. Rotate each one exactly like the main merger.
            deepstack_path = getattr(model.meta, "vision_deepstack_mergers", None)
            if deepstack_path:
                try:
                    deepstack_list = get_nested_attr(model.model, deepstack_path)
                except AttributeError:
                    deepstack_list = None
                if deepstack_list is not None:
                    n = len(deepstack_list)
                    logger.info(
                        "Rotating %d deepstack mergers under %s "
                        "(vision_Q forward on linear_fc1, text_Q inverse on linear_fc2)",
                        n,
                        deepstack_path,
                    )
                    for i in range(n):
                        child_path = f"{deepstack_path}.{i}"
                        self.rotate_merger(model, vision_Q, text_Q, child_path)

        model.cpu()
        interface.model = model

        return interface
