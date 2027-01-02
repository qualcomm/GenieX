# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from ctypes import POINTER, cast, create_string_buffer

import pytest

from geniex import modeling
from geniex._ffi._types import geniex_LlmGenerateOutput, geniex_VlmGenerateOutput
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


@pytest.mark.parametrize(
    ('raw', 'text', 'thinking'),
    [
        ('<think>partial reasoning', '', 'partial reasoning'),
        ('prefix <think>partial reasoning', 'prefix', 'partial reasoning'),
        ('<think>', '', ''),
        ('ordinary partial answer', 'ordinary partial answer', None),
        ('<think>a</think>answer<think>b', 'answer', 'a'),
    ],
)
def test_from_raw_truncated_thinking(raw, text, thinking):
    profile = ProfileData(stop_reason='length')
    out = GenerateOutput.from_raw(raw, profile)
    assert (out.text, out.thinking) == (text, thinking)
    assert out.profile is profile


@pytest.mark.parametrize(
    ('raw', 'text', 'thinking'),
    [
        ('I should use the <think> tag', '', 'I should use the <think> tag'),
        ('a <think> b</think>answer', 'answer', 'a <think> b'),
        ('<think>partial', '', 'partial'),
        ('<think>done</think>answer', 'answer', 'done'),
        ('', '', ''),
    ],
)
def test_from_raw_restores_prompt_opener(raw, text, thinking):
    profile = ProfileData(stop_reason='length')
    out = GenerateOutput.from_raw(raw, profile, prompt='assistant\n<think>\n')
    assert (out.text, out.thinking) == (text, thinking)
    assert out.profile is profile


@pytest.mark.parametrize(
    'model_type, output_type',
    [
        (modeling.GenieXLLM, geniex_LlmGenerateOutput),
        (modeling.GenieXVLM, geniex_VlmGenerateOutput),
    ],
)
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    'rc, reason', [(0, 'length'), (modeling.GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH, 'context_length')]
)
@pytest.mark.parametrize(
    'prompt, expected',
    [
        ('assistant\n<think>\n', ('', 'partial reasoning')),
        ('assistant\n<think></think>\n', ('partial reasoning', None)),
        ('ordinary question', ('partial reasoning', None)),
    ],
)
def test_generate_truncated_prompt_prefill(monkeypatch, model_type, output_type, stream, prompt, expected, rc, reason):
    # Simulate the native result from a generation stopped at max_new_tokens.
    raw = create_string_buffer(b'partial reasoning')

    class FakeLibrary:
        def generate(self, _handle, _input, output):
            result = cast(output, POINTER(output_type)).contents
            result.full_text = cast(raw, modeling.c_void_p)
            result.profile_data.stop_reason = b'length'
            return rc

        geniex_llm_generate = generate
        geniex_vlm_generate = generate

        def geniex_free(self, _):
            pass

    monkeypatch.setattr(modeling, 'load_library', lambda: FakeLibrary())
    model = model_type(modeling.c_void_p())
    out = model.generate(prompt, stream=stream)
    if stream:
        list(out)
        out = out.output
    assert (out.text, out.thinking) == expected
    assert out.profile.stop_reason == reason
    if model_type is modeling.GenieXLLM:
        # The prompt is ignored when using caller-provided embeddings.
        out = model.generate(prompt, input_embd=[1.0], input_embd_dim=1, stream=stream)
        if stream:
            list(out)
            out = out.output
        assert (out.text, out.thinking) == ('partial reasoning', None)
        assert out.profile.stop_reason == reason
