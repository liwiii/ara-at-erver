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

"""Algorithm wrapper around :func:`convert_layernorm_to_rmsnorm`.

Makes LN -> RMS available as a first-class pipeline step::

    quantization:
        pipeline:
            - outlier_reduction
        outlier_reduction:
            algorithm: LnToRmsConversion
            ln_to_rms:
                target_submodule: visual
                extra_linears_for_final_norm:
                    - visual.merger.linear_fc1

After this stage finishes, the model has RMSNorm in place of LayerNorm and
can be fed to QuaRot / SpinQuant in a subsequent run. Alternatively, set
``pre_convert_ln_to_rms`` on the regular ``OutlierReductionConfig`` so this
runs inline before QuaRot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from GenAIQuant.logger import logger

from ..base import OutlierReduction
from .conversion import LnToRmsConfig, convert_layernorm_to_rmsnorm

if TYPE_CHECKING:
    from GenAIQuant.config import Config
    from GenAIQuant.interfaces import ModuleInterface


def _build_ln_to_rms_config(raw: Mapping[str, Any] | None) -> LnToRmsConfig:
    """Build an ``LnToRmsConfig`` from a YAML/dict blob, validating keys."""
    if not raw:
        return LnToRmsConfig()
    raw = dict(raw)
    known = {f.name for f in LnToRmsConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = set(raw.keys()) - known
    if unknown:
        raise ValueError(
            f"Unknown ln_to_rms config keys: {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    # Coerce sequence-ish fields that may arrive as lists.
    if "extra_linears_for_final_norm" in raw and raw["extra_linears_for_final_norm"]:
        raw["extra_linears_for_final_norm"] = tuple(raw["extra_linears_for_final_norm"])
    if "target_patterns" in raw and raw["target_patterns"]:
        raw["target_patterns"] = tuple(raw["target_patterns"])
    if "embedding_attr_candidates" in raw and raw["embedding_attr_candidates"]:
        raw["embedding_attr_candidates"] = tuple(raw["embedding_attr_candidates"])
    return LnToRmsConfig(**raw)


class LnToRmsConversion(OutlierReduction):
    """Stand-alone LayerNorm -> RMSNorm conversion.

    Why "OutlierReduction": semantically, it is a graph-level preprocessing
    step that enables rotation-based outlier reduction. Placing it under the
    same pipeline slot lets users swap between LnToRmsConversion, QuaRot, and
    SpinQuant by changing a single ``algorithm:`` field, and chain them by
    running the pipeline twice with intermediate save / reload (see
    ``apply_in_place`` in ``ln_to_rms_preprocessor`` for the inline path).
    """

    def __init__(self, config: "Config") -> None:
        # OutlierReduction.__init__ stores config.quantization.outlier_reduction as self.config.
        super().__init__(config)

    def forward(self, interface: "ModuleInterface", **kwargs) -> "ModuleInterface":  # noqa: ARG002
        raw = getattr(self.config, "ln_to_rms", None) or {}
        ln_cfg = _build_ln_to_rms_config(raw)

        model_obj = interface.model
        root = model_obj.model

        logger.info(
            "LnToRmsConversion: starting conversion (target_submodule=%s)",
            ln_cfg.target_submodule,
        )
        convert_layernorm_to_rmsnorm(root, ln_cfg, log_fn=logger.info)

        model_obj.layernorm_fused = True
        interface.model.model = root
        return interface


def apply_in_place(
    interface: "ModuleInterface",
    raw_cfg: Mapping[str, Any] | None,
) -> None:
    """Run the conversion against an open interface, without going through the pipeline.

    Used by SpinQuant / QuaRot to optionally pre-convert LayerNorms inside
    their own ``forward``. ``raw_cfg`` is the ``pre_convert_ln_to_rms`` blob
    on ``OutlierReductionConfig``; ``None`` or empty dict is a no-op.
    """
    if not raw_cfg:
        return
    if isinstance(raw_cfg, Mapping):
        enabled = raw_cfg.get("enabled", True)
        if not enabled:
            return
        # Strip the gate flag before building the dataclass.
        body = {k: v for k, v in raw_cfg.items() if k != "enabled"}
    else:
        body = {}

    ln_cfg = _build_ln_to_rms_config(body)
    model_obj = interface.model
    convert_layernorm_to_rmsnorm(model_obj.model, ln_cfg, log_fn=logger.info)
    model_obj.layernorm_fused = True
