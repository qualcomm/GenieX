# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest

from geniex.generation.output import GenerateOutput, ProfileData


@pytest.mark.parametrize(
    ('raw', 'text', 'thinking'),
    [
        ('<think>\nadd them\n</think>\n\n2 + 3 = 5.', '2 + 3 = 5.', 'add them'),
        # The template put <think> in the prompt (LFM3, MiniCPM5), so only the closer is generated.
        ('add them</think>2 + 3 = 5.', '2 + 3 = 5.', 'add them'),
        ('\nadd them\n</think>\n\n2 + 3 = 5.', '2 + 3 = 5.', 'add them'),
        ('2 + 3 = 5.', '2 + 3 = 5.', None),
    ],
)
def test_from_raw_splits_thinking(raw, text, thinking):
    out = GenerateOutput.from_raw(raw, ProfileData())
    assert (out.text, out.thinking) == (text, thinking)
