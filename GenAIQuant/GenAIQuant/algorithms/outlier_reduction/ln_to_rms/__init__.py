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

"""LayerNorm -> RMSNorm conversion utilities and Algorithm wrapper.

Used to make a VLM visual tower QuaRot/SpinQuant-compatible (rotation
algorithms need RMSNorm semantics — they commute with rotations, LayerNorm
does not because of the mean-centring step).
"""

from .conversion import (
    LnToRmsConfig,
    RMSNorm,
    convert_layernorm_to_rmsnorm,
    fuse_affine_into_linear,
    recenter_out_proj,
)
from .ln_to_rms import LnToRmsConversion, apply_in_place

__all__ = [
    "LnToRmsConversion",
    "LnToRmsConfig",
    "RMSNorm",
    "convert_layernorm_to_rmsnorm",
    "apply_in_place",
    "fuse_affine_into_linear",
    "recenter_out_proj",
]
