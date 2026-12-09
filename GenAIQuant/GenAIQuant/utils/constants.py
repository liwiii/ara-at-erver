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

import os

CHECKPOINT_FOLDER = "checkpoints"
OUTLIER_REDUCTION_CHECKPOINT_FOLDER = os.path.join(CHECKPOINT_FOLDER, "quarot")

DEQUANT_OUTPUT_DIR = "dequant"
FLOAT_OUTPUT_DIR = "float"

DEQUANT_EVALUATION_DIR = "dequant_eval"
FLOAT_EVALUALTION_DIR = "float_eval"

BIT_ALLOCATION_FILENAME = "bit_allocation.json"
ROTATION_MATRICE_FILENAME = "rotation_matrices.pt"
