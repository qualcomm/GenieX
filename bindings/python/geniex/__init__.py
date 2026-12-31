# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from . import model_manager
from ._ffi._api import (
    GenieXError,
    deinit,
    get_compute_unit_list,
    get_plugin_version,
    get_qairt_runtime_path,
    get_runtime_list,
    init,
    set_llama_cpp_hexagon_config,
    set_log_level,
    set_qairt_runtime_path,
    version,
)
from ._version import __version__
from .auto import AutoModelForCausalLM, AutoModelForSpeechSeq2Seq, AutoModelForVision2Seq, resolve_device_map
from .chat_template import ChatTemplateGrammar, ChatTemplateOutput, GrammarTrigger
from .generation import GenerateOutput, ProfileData, TextIteratorStreamer, TranscribeOutput, TranscribeUnit
from .modeling import GenieXASR, GenieXLLM, GenieXVLM

__all__ = [
    '__version__',
    'AutoModelForCausalLM',
    'AutoModelForSpeechSeq2Seq',
    'ChatTemplateGrammar',
    'ChatTemplateOutput',
    'GrammarTrigger',
    'AutoModelForVision2Seq',
    'GenieXASR',
    'GenieXError',
    'GenieXLLM',
    'GenieXVLM',
    'GenerateOutput',
    'ProfileData',
    'TextIteratorStreamer',
    'TranscribeOutput',
    'TranscribeUnit',
    'init',
    'deinit',
    'set_log_level',
    'set_llama_cpp_hexagon_config',
    'set_qairt_runtime_path',
    'get_qairt_runtime_path',
    'version',
    'get_plugin_version',
    'get_runtime_list',
    'get_compute_unit_list',
    'resolve_device_map',
    'model_manager',
]
