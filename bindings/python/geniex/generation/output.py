# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .._ffi._types import geniex_ProfileData

_THINK_RE = re.compile(r'<think>(.*?)</think>', re.DOTALL)


def _format_us(us: int) -> str:
    if us <= 0:
        return '0 µs'
    if us < 1_000:
        return f'{us} µs'
    if us < 1_000_000:
        return f'{us / 1_000:.1f} ms'
    return f'{us / 1_000_000:.2f} s'


@dataclass(repr=False)
class ProfileData:
    ttft: int = 0
    media_time: int = 0
    prompt_time: int = 0
    decode_time: int = 0
    prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_speed: float = 0.0
    decode_speed: float = 0.0
    draft_n_total: int = 0
    draft_n_accepted: int = 0
    stop_reason: str | None = None
    backend: str | None = None
    device: str | None = None
    quant: str | None = None
    model_path: str | None = None

    @classmethod
    def from_c(cls, c: geniex_ProfileData) -> 'ProfileData':
        stop = c.stop_reason.decode() if c.stop_reason else None
        return cls(
            ttft=c.ttft,
            media_time=c.media_time,
            prompt_time=c.prompt_time,
            decode_time=c.decode_time,
            prompt_tokens=c.prompt_tokens,
            total_prompt_tokens=c.total_prompt_tokens,
            generated_tokens=c.generated_tokens,
            prefill_speed=c.prefill_speed,
            decode_speed=c.decoding_speed,
            draft_n_total=c.draft_n_total,
            draft_n_accepted=c.draft_n_accepted,
            stop_reason=stop,
        )

    def __repr__(self) -> str:
        return (
            f'ProfileData('
            f'ttft={_format_us(self.ttft)}, '
            f'media_time={_format_us(self.media_time)}, '
            f'prompt_time={_format_us(self.prompt_time)}, '
            f'decode_time={_format_us(self.decode_time)}, '
            f'prompt_tokens={self.prompt_tokens} tok, '
            f'total_prompt_tokens={self.total_prompt_tokens} tok, '
            f'generated_tokens={self.generated_tokens} tok, '
            f'prefill_speed={self.prefill_speed:.1f} tok/s, '
            f'decode_speed={self.decode_speed:.1f} tok/s, '
            f'stop_reason={self.stop_reason}, '
            f'backend={self.backend}, '
            f'device={self.device}, '
            f'quant={self.quant}, '
            f'model_path={self.model_path})'
        )


@dataclass
class GenerateOutput:
    text: str = ''
    thinking: str | None = None
    profile: ProfileData = field(default_factory=ProfileData)

    @classmethod
    def from_raw(cls, full_text: str, profile: ProfileData) -> 'GenerateOutput':
        # Templates such as LFM3 and MiniCPM5 end the prompt with <think>, so
        # the completion starts mid-thought and only carries the closer.
        head, closer, tail = full_text.partition('</think>')
        if closer and '<think>' not in head:
            return cls(text=tail.strip(), thinking=head.strip(), profile=profile)
        thinking: str | None = None
        text = full_text
        m = _THINK_RE.search(full_text)
        if m:
            thinking = m.group(1).strip()
            text = _THINK_RE.sub('', full_text).strip()
        return cls(text=text, thinking=thinking, profile=profile)


@dataclass
class TranscribeUnit:
    """One timestamped segment or word; times in seconds."""

    text: str
    start: float
    end: float
    confidence: float


@dataclass
class TranscribeOutput:
    text: str
    units: list[TranscribeUnit] = field(default_factory=list)
    profile: ProfileData = field(default_factory=ProfileData)
