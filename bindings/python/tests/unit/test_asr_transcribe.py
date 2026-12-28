# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""GenieXASR.transcribe turns the C result arrays into TranscribeOutput."""

from __future__ import annotations

from ctypes import POINTER, c_char_p, c_float, c_void_p, cast, create_string_buffer

import geniex.modeling as modeling


class _FakeLib:
    def __init__(self):
        self._keep = []

    def _c(self, obj):
        self._keep.append(obj)
        return obj

    def geniex_asr_transcribe(self, _handle, inp_ref, out_ref):
        inp = inp_ref._obj
        assert inp.audio_path == b'a.wav'
        assert inp.config.contents.timestamps == b'segment'
        r = out_ref._obj.result
        texts = self._c((c_void_p * 2)(*(cast(self._c(create_string_buffer(t)), c_void_p) for t in (b'hi', b'there'))))
        r.transcript = cast(self._c(create_string_buffer(b'hi there')), c_void_p)
        r.unit_texts = cast(texts, POINTER(c_void_p))
        r.timestamps = cast(self._c((c_float * 4)(0.0, 1.0, 1.0, 2.5)), POINTER(c_float))
        r.confidence_scores = cast(self._c((c_float * 2)(0.5, 0.75)), POINTER(c_float))
        r.unit_count = 2
        out_ref._obj.profile_data.stop_reason = c_char_p(b'eos')
        return 0

    def geniex_free(self, _p):
        pass

    def geniex_asr_destroy(self, _handle):
        return 0


def test_transcribe_maps_units(monkeypatch):
    monkeypatch.setattr(modeling, 'load_library', _FakeLib)
    out = modeling.GenieXASR(c_void_p(1)).transcribe('a.wav', timestamps='segment')
    assert out.text == 'hi there'
    assert [(u.text, u.start, u.end, u.confidence) for u in out.units] == [
        ('hi', 0.0, 1.0, 0.5),
        ('there', 1.0, 2.5, 0.75),
    ]
    assert out.profile.stop_reason == 'eos'
