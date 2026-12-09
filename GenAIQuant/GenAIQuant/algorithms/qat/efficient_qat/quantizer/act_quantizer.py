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

from __future__ import annotations

import torch
import torch.nn as nn

from .quantizer import clamp_ste

CLIPMIN = 1e-6
CLIPMAX = 1e6
EPSILON = 1.22443e-15


class ActivationQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 8,
        group_size: int | None = None,
        symmetric: bool = True,
        dynamic: bool = True,
        is_two_power: bool = True,
        signed: bool = True,
        rounding_mode: str = "banker",
    ):
        super().__init__()
        assert 2 <= n_bits <= 16, "bitwidth not supported"
        self.n_bits = int(n_bits)
        self.symmetric = bool(symmetric)
        # offset_enabled == asymmetric in qdq_group's language.
        self.offset_enabled = not self.symmetric
        self.dynamic = bool(dynamic)
        self.is_two_power = bool(is_two_power)
        self.signed = bool(signed)
        # "banker" (round-half-even, torch default) or "hardware" (round-half-up,
        # matching the Ara2 requant step). Threaded through qdq_group below.
        self.rounding_mode = rounding_mode
        from GenAIQuant.evaluation.qdq import round_ste_for  # lazy (see top note)

        self._round = round_ste_for(rounding_mode)

        if group_size in (None, 0, -1):
            self.group_size = None
        else:
            self.group_size = int(group_size)

        self.enable = True
        # Static-mode state. Built lazily via `calibrate()`.
        self._static_initialized = False
        self.register_parameter("scale", None)
        self.register_parameter("offset", None)

    def extra_repr(self) -> str:  # pragma: no cover - debug helper
        return (
            f"n_bits={self.n_bits}, group_size={self.group_size}, "
            f"symmetric={self.symmetric}, dynamic={self.dynamic}, "
            f"is_two_power={self.is_two_power}, signed={self.signed}, "
            f"enable={self.enable}"
        )

    def change_n_bits(self, n_bits: int) -> None:
        self.n_bits = int(n_bits)
        # Cached static scales were computed for a different bit-width.
        self._static_initialized = False

    def _int_range(self) -> tuple[int, int]:
        if self.signed:
            return -(2 ** (self.n_bits - 1)), (2 ** (self.n_bits - 1)) - 1
        return 0, (2**self.n_bits) - 1

    def _resolve_group_size(self, last_dim: int) -> int:
        if self.group_size is None:
            return last_dim
        if last_dim % self.group_size == 0:
            return self.group_size
        # Irregular dim: fall back to per-row to stay robust rather than
        # silently pad and shift the distribution.
        return last_dim

    # ------------------------------------------------------------------
    # Core math -> matches qdq_group exactly (banker rounding).
    # ------------------------------------------------------------------
    def _compute_scale_offset(
        self, xmin: torch.Tensor, xmax: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        unsigned_min, unsigned_max = 0, (2**self.n_bits) - 1
        signed_min, signed_max = -(2 ** (self.n_bits - 1)), (2 ** (self.n_bits - 1)) - 1

        if self.is_two_power:
            if self.offset_enabled:
                diff = xmax - xmin
                new_max = diff + EPSILON
                int_part = torch.floor(torch.log2(new_max)) + torch.ones_like(new_max)
                frac_part = self.n_bits * torch.ones_like(int_part) - int_part
                scale = (2**frac_part).pow(-1).clamp(min=CLIPMIN, max=CLIPMAX)
                offset = self._round(-xmin / scale)
                return scale, offset
            else:
                abs_max = torch.max(xmax.abs(), xmin.abs()) + EPSILON
                int_part = torch.floor(torch.log2(abs_max)) + torch.ones_like(abs_max)
                shift = (self.n_bits - 1) if self.signed else self.n_bits
                frac_part = shift * torch.ones_like(int_part) - int_part
                scale = (2**frac_part).pow(-1).clamp(min=CLIPMIN, max=CLIPMAX)
                return scale, None
        else:
            if self.offset_enabled:
                scale = ((xmax - xmin) / unsigned_max).clamp(min=CLIPMIN, max=CLIPMAX)
                offset = self._round(-xmin / scale)
                return scale, offset
            else:
                abs_max = torch.max(xmax.abs(), xmin.abs())
                denom = signed_max if self.signed else unsigned_max
                scale = (abs_max / denom).clamp(min=CLIPMIN, max=CLIPMAX)
                return scale, None

    def _quantize_dequantize(
        self,
        x_f32: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor | None,
    ) -> torch.Tensor:
        qmin, qmax = self._int_range()
        if self.offset_enabled:
            assert offset is not None
            x_int = self._round(x_f32 / scale) + offset
            x_int = x_int.clamp(0, (2**self.n_bits) - 1)
            return (x_int - offset) * scale
        else:
            x_int = self._round(x_f32 / scale).clamp(qmin, qmax)
            return x_int * scale

    # ------------------------------------------------------------------
    # Forward paths
    # ------------------------------------------------------------------
    def _quantize_dynamic(self, x: torch.Tensor) -> torch.Tensor:
        """Dynamic per-batch fake quant, delegated to the canonical ``qdq_group``.

        Delegating keeps training and inference numerically identical: any
        change to clamp ranges / EPSILON / two-power formula propagates through
        one code path. The explicit FP32 cast protects bf16/fp16 training from
        underflow when absmax/qmax lands in the denormal range.
        """
        orig_dtype = x.dtype
        last_dim = x.shape[-1]

        gs = self._resolve_group_size(last_dim)
        effective_group_size: int | None = None if gs == last_dim else gs

        from GenAIQuant.evaluation.qdq import qdq_group  # lazy (see top note)

        out = qdq_group(
            x.float(),
            n_bits=self.n_bits,
            group_size=effective_group_size,
            axis=-1,
            offset_enabled=self.offset_enabled,
            is_two_power=self.is_two_power,
            signed=self.signed,
            rounding_mode=self.rounding_mode,
        )
        return out.to(orig_dtype)

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor) -> None:
        """Populate static-mode scale (and offset) from a warmup batch.

        Must be called before the optimizer is built when ``dynamic=False`` so
        the scale ``nn.Parameter`` exists at optimizer construction time.
        """
        last_dim = x.shape[-1]
        gs = self._resolve_group_size(last_dim)
        flat = x.detach().reshape(-1, gs).float()
        xmin = flat.amin(dim=-1, keepdim=True)
        xmax = flat.amax(dim=-1, keepdim=True)
        scale, offset = self._compute_scale_offset(xmin, xmax)
        scale_mean = scale.mean(dim=0, keepdim=True).contiguous()
        self.scale = nn.Parameter(scale_mean.to(x.device), requires_grad=True)
        if offset is not None:
            offset_mean = offset.mean(dim=0, keepdim=True).contiguous()
            self.offset = nn.Parameter(
                offset_mean.to(x.device), requires_grad=self.offset_enabled
            )
        self._static_initialized = True

    def _quantize_static(self, x: torch.Tensor) -> torch.Tensor:
        if not self._static_initialized or self.scale is None:
            raise RuntimeError(
                "ActivationQuantizer is in static mode but has not been "
                "calibrated. Call ``calibrate(x)`` with a representative batch "
                "before building the optimizer (or set a_dynamic=True)."
            )
        orig_shape = x.shape
        orig_dtype = x.dtype
        last_dim = orig_shape[-1]
        gs = self._resolve_group_size(last_dim)

        x_f = x.reshape(-1, gs).float()
        scale = clamp_ste(self.scale.float(), CLIPMIN, CLIPMAX)
        offset = None
        if self.offset_enabled and self.offset is not None:
            offset = clamp_ste(
                self._round(self.offset.float()), 0, (2**self.n_bits) - 1
            )
        x_dq = self._quantize_dequantize(x_f, scale, offset)
        return x_dq.reshape(orig_shape).to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.dynamic:
            return self._quantize_dynamic(x)
        return self._quantize_static(x)
