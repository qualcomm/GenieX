# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit coverage for the #763 _cmd_chat load-banner: it must read plugin/device
from ``model._meta`` instead of calling ``resolve_device_map`` a second time."""

from __future__ import annotations

import re

from geniex import cli as cli_module

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


class _FakeLLM:
    def __init__(self, meta):
        self._meta = meta

    def close(self):
        pass


def _run_chat(monkeypatch, capsys, meta, extra_args=()):
    monkeypatch.setattr(cli_module, '_ensure_downloaded', lambda *a, **kw: None)
    loads = []

    def from_pretrained(cls, *a, **kw):
        loads.append(kw)
        return _FakeLLM(meta)

    monkeypatch.setattr(cli_module.AutoModelForCausalLM, 'from_pretrained', classmethod(from_pretrained))
    monkeypatch.setattr(cli_module, '_run_turn', lambda *a, **kw: None)

    args = cli_module._build_parser().parse_args(
        ['chat', 'org/repo', '--prompt', 'hi', '--max-tokens', '8', *extra_args]
    )
    rc = cli_module._cmd_chat(args)
    out = ANSI_RE.sub('', capsys.readouterr().out)
    return rc, out, loads[0]


def test_banner_prints_backend_and_device_from_meta(monkeypatch, capsys):
    rc, out, _ = _run_chat(monkeypatch, capsys, {'backend': 'llama_cpp', 'device': 'HTP0'})
    assert rc == 0
    assert 'done (llm,' in out
    assert 'llama_cpp:HTP0' in out


def test_banner_falls_back_to_args_device_when_meta_missing(monkeypatch, capsys):
    rc, out, _ = _run_chat(monkeypatch, capsys, None)
    assert rc == 0
    assert 'done (llm,' in out
    assert 'auto' in out


def test_banner_uses_backend_only_when_device_missing(monkeypatch, capsys):
    rc, out, _ = _run_chat(monkeypatch, capsys, {'backend': 'qairt', 'device': None})
    assert rc == 0
    assert 'qairt' in out
    assert 'qairt:' not in out


def test_chat_forwards_hmx_and_batch_options(monkeypatch, capsys):
    rc, _, options = _run_chat(
        monkeypatch,
        capsys,
        None,
        [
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
        ],
    )
    assert rc == 0
    assert options['n_batch'] == 2048
    assert options['n_ubatch'] == 1024
    assert options['hex_mm_select'] == 3
    assert options['hex_mm_fwht'] == 1
    assert options['hex_fa_select'] == 2
