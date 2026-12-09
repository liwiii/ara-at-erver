# SPDX-License-Identifier: Apache-2.0
# MODIFIED IMPLEMENTATION: Adapted from 'gptq.py' in the Apache 2.0 GPTQ repo
# Source: https://github.com/IST-DASLab/gptq/blob/main/zeroShot/models/gptq.py
#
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


import math
import time

import torch
import torch.nn as nn
import transformers

from GenAIQuant.logger import logger

from ...utils.quantizers import quantize


def _factorize_hessian(
    hessian: torch.Tensor,
    *,
    device: torch.device | str,
    columns: int,
    percdamp: float,
) -> torch.Tensor:
    """
    Factorize a GPTQ Hessian with bounded damping retries.

    Distributed reduction and rotated calibration can introduce small numerical
    asymmetries that make the matrix fail a direct Cholesky despite being close
    to positive definite. Symmetrize first and progressively increase diagonal
    damping before giving up.
    """
    hessian = ((hessian + hessian.transpose(-1, -2)) * 0.5).contiguous()

    diag_values = torch.diag(hessian)
    damp = percdamp * torch.mean(diag_values).abs()
    eps = torch.finfo(hessian.dtype).eps * max(columns, 1)

    if not torch.isfinite(damp) or damp.item() <= 0:
        damp = hessian.new_tensor(eps)
    else:
        damp = torch.clamp(damp, min=eps)

    diag = torch.arange(columns, device=device)
    last_error: RuntimeError | None = None

    for _ in range(8):
        trial = hessian.clone()
        trial[diag, diag] += damp
        try:
            trial = torch.linalg.cholesky(trial)
            trial = torch.cholesky_inverse(trial)
            return torch.linalg.cholesky(trial, upper=True)
        except RuntimeError as err:
            last_error = err
            damp = damp * 10

    assert last_error is not None
    raise RuntimeError(
        "GPTQ Hessian factorization failed after adaptive damping retries."
    ) from last_error


class GPTQ_Quantizer:
    DEBUG = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device

        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros(
            (self.columns, self.columns), device=self.dev
        )  # Hessian metrix
        self.nsamples = 0  # no of samples for the quant process

    def add_batch(
        self, inp, out
    ):  # inp and out are tensors equal to input output of layer
        if self.DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(
            self.layer, transformers.Conv1D
        ):  # looking here for linear layer
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if isinstance(self.layer, nn.Conv2d):
            unfold = nn.Unfold(  # trying to extract patches from image tensor
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=self.layer.padding,
                stride=self.layer.stride,
            )
            inp = unfold(inp)
            inp = inp.permute([1, 0, 2])
            inp = inp.flatten(1)

        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        # inp = inp.float()
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        # self.H += 2 / self.nsamples * inp.matmul(inp.t())
        self.H += inp.matmul(inp.t())

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize: int | None = -1,
        actorder=False,
        static_groups=False,
    ):
        if groupsize is None:
            groupsize = -1

        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        tick = time.time()

        if not self.quantizer.ready():
            self.quantizer.find_params(W, weight=True)

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if static_groups:
            import copy

            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i : (i + groupsize)], weight=True)
                groups.append(quantizer)

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            invperm = torch.argsort(perm)

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        Hinv = _factorize_hessian(
            H, device=self.dev, columns=self.columns, percdamp=percdamp
        )

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(
                                W[:, (i1 + i) : (i1 + i + groupsize)], weight=True
                            )
                    else:
                        idx = i1 + i
                        if actorder:
                            idx = perm[idx]
                        self.quantizer = groups[idx // groupsize]

                q = quantize(
                    w.unsqueeze(1),
                    self.quantizer.scale,
                    self.quantizer.zero,
                    self.quantizer.maxq,
                ).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

            if self.DEBUG:
                self.layer.weight.data[:, :i2] = Q[:, :i2]
                self.layer.weight.data[:, i2:] = W[:, i2:]
                print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))
                print(torch.sum(Losses))

        if str(self.dev) != "cpu":
            torch.cuda.synchronize()

        error = torch.sum(Losses).item()
        logger.debug(
            f"Error: {error:.8f} -- Time taken: {time.time() - tick:.2f} s",
        )

        if actorder:
            Q = Q[:, invperm]

        if isinstance(self.layer, transformers.Conv1D):
            Q = Q.t()
        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        if self.DEBUG:
            print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))

    def free(self):
        if self.DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        self.Losses = None
        self.Trace = None
        if str(self.dev) != "cpu":
            torch.cuda.empty_cache()
