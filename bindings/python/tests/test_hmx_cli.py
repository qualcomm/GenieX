# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from geniex.cli import _build_parser


def test_hmx_and_batch_flags():
    args = _build_parser().parse_args(
        [
            'chat',
            'model.gguf',
            '--n-batch',
            '2048',
            '--n-ubatch',
            '1024',
            '--hex-mm-select',
            '3',
            '--hex-mm-fwht',
            '1',
            '--hex-fa-select',
            '2',
        ]
    )
    assert (args.n_batch, args.n_ubatch) == (2048, 1024)
    assert (args.hex_mm_select, args.hex_mm_fwht, args.hex_fa_select) == (3, 1, 2)
