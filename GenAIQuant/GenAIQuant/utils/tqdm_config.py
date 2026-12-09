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

import sys

import tqdm as tqdm_module

_OriginalTqdm = tqdm_module.tqdm


class PatchedTqdm(_OriginalTqdm):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("ncols", 100)
        super().__init__(*args, **kwargs)

    def close(self):
        super().close()
        # Force a newline after the bar finishes
        # sys.stderr.write("\n")
        sys.stderr.flush()


tqdm_module.tqdm = PatchedTqdm
