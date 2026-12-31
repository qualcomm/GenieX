# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""ctypes struct/type definitions mirroring sdk/include/geniex.h."""

from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_uint32,
    c_void_p,
)

# ---------------------------------------------------------------------------
# Callback types
# ---------------------------------------------------------------------------

# bool (*geniex_token_callback)(const char* token, void* user_data)
geniex_token_callback = CFUNCTYPE(c_bool, c_char_p, c_void_p)

# ---------------------------------------------------------------------------
# geniex_ProfileData
# ---------------------------------------------------------------------------


class geniex_ProfileData(Structure):
    _fields_ = [
        ('ttft', c_int64),
        ('media_time', c_int64),
        ('prompt_time', c_int64),
        ('decode_time', c_int64),
        ('prompt_tokens', c_int64),
        ('total_prompt_tokens', c_int64),
        ('generated_tokens', c_int64),
        ('prefill_speed', c_double),
        ('decoding_speed', c_double),
        ('draft_n_total', c_int64),
        ('draft_n_accepted', c_int64),
        ('stop_reason', c_char_p),
    ]


# ---------------------------------------------------------------------------
# geniex_ToolCall
# ---------------------------------------------------------------------------


class geniex_ToolCall(Structure):
    _fields_ = [
        ('id', c_char_p),
        ('name', c_char_p),
        ('arguments', c_char_p),  # JSON string
    ]


# ---------------------------------------------------------------------------
# Chat-template grammar
# ---------------------------------------------------------------------------


class geniex_GrammarTrigger(Structure):
    _fields_ = [
        ('trigger_type', c_int32),
        ('value', c_void_p),
        ('token', c_int32),
    ]


class geniex_ChatTemplateGrammar(Structure):
    _fields_ = [
        ('grammar_type', c_int32),
        ('grammar', c_void_p),
        ('lazy', c_bool),
        ('generation_prompt', c_void_p),
        ('triggers', POINTER(geniex_GrammarTrigger)),
        ('trigger_count', c_int32),
        ('preserved_tokens', POINTER(c_int32)),
        ('preserved_token_count', c_int32),
    ]


# ---------------------------------------------------------------------------
# geniex_SamplerConfig
# ---------------------------------------------------------------------------


class geniex_SamplerConfig(Structure):
    _fields_ = [
        ('temperature', c_float),
        ('top_p', c_float),
        ('top_k', c_int32),
        ('min_p', c_float),
        ('repetition_penalty', c_float),
        ('presence_penalty', c_float),
        ('frequency_penalty', c_float),
        ('seed', c_int32),
        ('grammar_path', c_char_p),
        ('grammar_string', c_char_p),
        ('ignore_eos', c_bool),
        ('chat_template_grammar', geniex_ChatTemplateGrammar),
        ('set_fields', c_uint32),
    ]


# geniex_SamplerField bits, keyed by geniex_SamplerConfig field name.
GENIEX_SAMPLER_FIELDS = {
    'temperature': 1 << 0,
    'top_p': 1 << 1,
    'top_k': 1 << 2,
    'min_p': 1 << 3,
    'repetition_penalty': 1 << 4,
    'presence_penalty': 1 << 5,
    'frequency_penalty': 1 << 6,
    'seed': 1 << 7,
}


# ---------------------------------------------------------------------------
# geniex_GenerationConfig
# ---------------------------------------------------------------------------


class geniex_GenerationConfig(Structure):
    _fields_ = [
        ('max_tokens', c_int32),
        ('stop', POINTER(c_char_p)),
        ('stop_count', c_int32),
        ('sampler_config', POINTER(geniex_SamplerConfig)),
        ('image_paths', POINTER(c_char_p)),
        ('image_count', c_int32),
        ('audio_paths', POINTER(c_char_p)),
        ('audio_count', c_int32),
        ('sliding_window', c_bool),
        ('sliding_window_n_keep', c_int32),
    ]


# ---------------------------------------------------------------------------
# geniex_ModelConfig
# ---------------------------------------------------------------------------


class geniex_ModelConfig(Structure):
    _fields_ = [
        ('n_ctx', c_int32),
        ('n_threads', c_int32),
        ('n_threads_batch', c_int32),
        ('n_batch', c_int32),
        ('n_ubatch', c_int32),
        ('n_seq_max', c_int32),
        ('n_gpu_layers', c_int32),
        ('chat_template_path', c_char_p),
        ('chat_template_content', c_char_p),
        ('spec_type', c_char_p),
        ('spec_draft_model', c_char_p),
        ('spec_n_max', c_int32),
        ('spec_n_min', c_int32),
        ('spec_p_min', c_float),
        ('power_mode', c_uint32),
        ('load_mode', c_char_p),
        ('lazy_mode', c_char_p),
        ('no_repack', c_bool),
    ]


class geniex_LlamaCppHexagonConfig(Structure):
    _fields_ = [
        ('mm_select', c_int32),
        ('mm_fwht', c_int32),
        ('fa_select', c_int32),
    ]


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------


class geniex_KvCacheSaveInput(Structure):
    _fields_ = [('path', c_char_p)]


class geniex_KvCacheSaveOutput(Structure):
    _fields_ = [('reserved', c_void_p)]


class geniex_KvCacheLoadInput(Structure):
    _fields_ = [('path', c_char_p)]


class geniex_KvCacheLoadOutput(Structure):
    _fields_ = [('reserved', c_void_p)]


# ---------------------------------------------------------------------------
# LLM structs
# ---------------------------------------------------------------------------


class geniex_LlmCreateInput(Structure):
    _fields_ = [
        ('model_path', c_char_p),
        ('tokenizer_path', c_char_p),
        ('config', geniex_ModelConfig),
        ('plugin_id', c_char_p),
        ('device_id', c_char_p),
    ]


class geniex_LlmGenerateInput(Structure):
    _fields_ = [
        ('prompt_utf8', c_char_p),
        ('config', POINTER(geniex_GenerationConfig)),
        ('on_token', geniex_token_callback),
        ('user_data', c_void_p),
        ('input_ids', POINTER(c_int32)),
        ('input_ids_count', c_int32),
        ('input_embd', POINTER(c_float)),
        ('input_embd_count', c_int32),
        ('input_embd_dim', c_int32),
    ]


class geniex_LlmGenerateOutput(Structure):
    _fields_ = [
        ('full_text', c_void_p),
        ('profile_data', geniex_ProfileData),
    ]


class geniex_LlmModelInfo(Structure):
    _fields_ = [
        ('vocab_size', c_int32),
        ('bos_token', c_int32),
        ('add_bos', c_int32),
        ('embd_dim', c_int32),
    ]


class geniex_LlmForwardLogitsInput(Structure):
    _fields_ = [
        ('input_ids', POINTER(c_int32)),
        ('input_ids_count', c_int32),
        ('all_positions', c_bool),
        ('top_n', c_int32),  # 0: full vocab per row. >0: keep only the top-N logits per row.
        ('prompt_utf8', c_char_p),
    ]


class geniex_LlmForwardLogitsOutput(Structure):
    _fields_ = [
        ('logits', POINTER(c_float)),  # caller frees with geniex_free
        ('token_ids', POINTER(c_int32)),  # NULL when top_n == 0; else [n_rows, row_width]; caller frees
        ('n_rows', c_int32),
        ('row_width', c_int32),  # top_n > 0 ? min(top_n, vocab_size) : vocab_size
        ('vocab_size', c_int32),
    ]


# Keep these layouts in field order with sdk/include/geniex.h.
class geniex_DecideOption(Structure):
    _fields_ = [
        ('key', c_char_p),
        ('key_is_bool', c_bool),
        ('description', c_char_p),
    ]


class geniex_DecideQuestion(Structure):
    _fields_ = [
        ('id', c_char_p),
        ('question_type', c_char_p),
        ('instructions', c_char_p),
        ('options', POINTER(geniex_DecideOption)),
        ('option_count', c_int32),
    ]


# State is text; callers serialize structured state before crossing the C ABI.
class geniex_DecideInput(Structure):
    _fields_ = [
        ('state', c_char_p),
        ('questions', POINTER(geniex_DecideQuestion)),
        ('question_count', c_int32),
        ('question_index', c_int32),
        ('image_paths', POINTER(c_char_p)),
        ('image_count', c_int32),
        ('audio_paths', POINTER(c_char_p)),
        ('audio_count', c_int32),
    ]


class geniex_DecideOutput(Structure):
    _fields_ = [
        ('logits', POINTER(c_float)),
        ('option_count', c_int32),
        ('input_tokens', c_int32),
        ('temperature', c_float),
        ('decision_type', c_void_p),  # SDK-owned pointer; decode before freeing with geniex_free
        ('probabilities', POINTER(c_float)),
    ]


class geniex_LlmChatMessage(Structure):
    _fields_ = [
        ('role', c_char_p),
        ('content', c_char_p),
        ('tool_calls', POINTER(geniex_ToolCall)),
        ('tool_call_count', c_int32),
        ('tool_call_id', c_char_p),
        ('tool_name', c_char_p),
        ('reasoning_content', c_char_p),
    ]


class geniex_LlmApplyChatTemplateInput(Structure):
    _fields_ = [
        ('messages', POINTER(geniex_LlmChatMessage)),
        ('message_count', c_int32),
        ('tools', c_char_p),
        ('enable_thinking', c_bool),
        ('add_generation_prompt', c_bool),
        ('parallel_tool_calls', c_bool),
    ]


class geniex_LlmApplyChatTemplateOutput(Structure):
    _fields_ = [
        ('formatted_text', c_void_p),
        ('chat_template_grammar', geniex_ChatTemplateGrammar),
    ]


# ---------------------------------------------------------------------------
# VLM structs
# ---------------------------------------------------------------------------


class geniex_VlmContent(Structure):
    _fields_ = [
        ('type', c_char_p),
        ('text', c_char_p),
    ]


class geniex_VlmChatMessage(Structure):
    _fields_ = [
        ('role', c_char_p),
        ('contents', POINTER(geniex_VlmContent)),
        ('content_count', c_int64),  # int64_t in geniex.h
        ('tool_calls', POINTER(geniex_ToolCall)),
        ('tool_call_count', c_int32),
        ('tool_call_id', c_char_p),
        ('tool_name', c_char_p),
        ('reasoning_content', c_char_p),
    ]


class geniex_VlmCreateInput(Structure):
    _fields_ = [
        ('model_path', c_char_p),
        ('mmproj_path', c_char_p),
        ('config', geniex_ModelConfig),
        ('plugin_id', c_char_p),
        ('device_id', c_char_p),
        ('vit_device_id', c_char_p),
        ('tokenizer_path', c_char_p),
    ]


class geniex_VlmGenerateInput(Structure):
    _fields_ = [
        ('prompt_utf8', c_char_p),
        ('config', POINTER(geniex_GenerationConfig)),
        ('on_token', geniex_token_callback),
        ('user_data', c_void_p),
    ]


class geniex_VlmGenerateOutput(Structure):
    _fields_ = [
        ('full_text', c_void_p),
        ('profile_data', geniex_ProfileData),
    ]


class geniex_VlmApplyChatTemplateInput(Structure):
    _fields_ = [
        ('messages', POINTER(geniex_VlmChatMessage)),
        ('message_count', c_int32),
        ('tools', c_char_p),
        ('enable_thinking', c_bool),
        ('grounding', c_bool),
        ('parallel_tool_calls', c_bool),
    ]


class geniex_VlmApplyChatTemplateOutput(Structure):
    _fields_ = [
        ('formatted_text', c_void_p),
        ('chat_template_grammar', geniex_ChatTemplateGrammar),
    ]


class geniex_VlmCapabilities(Structure):
    _fields_ = [
        ('supports_vision', c_bool),
        ('supports_audio', c_bool),
    ]


# ---------------------------------------------------------------------------
# ASR structs
# ---------------------------------------------------------------------------


class geniex_AsrConfig(Structure):
    _fields_ = [
        ('timestamps', c_char_p),
        ('beam_size', c_int32),
    ]


class geniex_AsrResult(Structure):
    _fields_ = [
        ('transcript', c_void_p),
        ('unit_texts', POINTER(c_void_p)),
        ('timestamps', POINTER(c_float)),
        ('confidence_scores', POINTER(c_float)),
        ('unit_count', c_int32),
    ]


class geniex_AsrCreateInput(Structure):
    _fields_ = [
        ('model_path', c_char_p),
        ('config', geniex_ModelConfig),
        ('plugin_id', c_char_p),
        ('device_id', c_char_p),
    ]


class geniex_AsrTranscribeInput(Structure):
    _fields_ = [
        ('audio_path', c_char_p),
        ('language', c_char_p),
        ('config', POINTER(geniex_AsrConfig)),
    ]


class geniex_AsrTranscribeOutput(Structure):
    _fields_ = [
        ('result', geniex_AsrResult),
        ('profile_data', geniex_ProfileData),
    ]


class geniex_AsrListSupportedLanguagesInput(Structure):
    _fields_ = [('reserved', c_void_p)]


class geniex_AsrListSupportedLanguagesOutput(Structure):
    _fields_ = [
        ('language_codes', POINTER(c_char_p)),
        ('language_count', c_int32),
    ]


# ---------------------------------------------------------------------------
# Plugin / device query structs
# ---------------------------------------------------------------------------


class geniex_GetPluginListOutput(Structure):
    _fields_ = [
        ('plugin_ids', POINTER(c_char_p)),
        ('plugin_count', c_int32),
    ]


class geniex_GetDeviceListInput(Structure):
    _fields_ = [('plugin_id', c_char_p)]


class geniex_GetDeviceListOutput(Structure):
    _fields_ = [
        ('device_ids', POINTER(c_char_p)),
        ('device_names', POINTER(c_char_p)),
        ('device_count', c_int32),
    ]


class geniex_ResolveDeviceInput(Structure):
    _fields_ = [
        ('plugin_id', c_char_p),
        ('model_name', c_char_p),
        ('mode', c_char_p),
        ('ngl_default', c_int32),
    ]


class geniex_ResolveDeviceOutput(Structure):
    _fields_ = [
        ('device_id', c_void_p),  # heap char*, caller frees with geniex_free
        ('ngl', c_int32),
        ('warning', c_void_p),  # heap char*, caller frees with geniex_free
    ]


# ---------------------------------------------------------------------------
# Model-manager structs (mirrors sdk/model-manager/include/geniex_model.h)
# ---------------------------------------------------------------------------

# geniex_ModelType enum
GENIEX_MODEL_TYPE_LLM = 0
GENIEX_MODEL_TYPE_VLM = 1
GENIEX_MODEL_TYPE_ASR = 2

# geniex_HubSource enum
GENIEX_HUB_AUTO = 0
GENIEX_HUB_HUGGINGFACE = 1
GENIEX_HUB_MODELSCOPE = 2
GENIEX_HUB_AIHUB = 3
GENIEX_HUB_VOLCES = 4
GENIEX_HUB_DOCKER = 5
GENIEX_HUB_LOCALFS = 127


class geniex_ModelPaths(Structure):
    _fields_ = [
        ('model_path', c_char_p),
        ('mmproj_path', c_char_p),
        ('tokenizer_path', c_char_p),
        ('model_dir', c_char_p),
        ('model_name', c_char_p),
        ('plugin_id', c_char_p),
        ('model_type', c_int32),
    ]


class geniex_ModelDetail(Structure):
    _fields_ = [
        ('name', c_char_p),
        ('model_name', c_char_p),
        ('plugin_id', c_char_p),
        ('model_type', c_int32),
        ('total_size', c_int64),
        ('precisions', POINTER(c_char_p)),
        ('precision_count', c_int32),
    ]


class geniex_ModelListDetailedOutput(Structure):
    _fields_ = [
        ('models', POINTER(geniex_ModelDetail)),
        ('count', c_int32),
    ]


class geniex_FileProgress(Structure):
    _fields_ = [
        ('file_name', c_char_p),
        ('downloaded_bytes', c_int64),
        ('total_bytes', c_int64),
    ]


# bool (*)(const geniex_FileProgress* files, int32_t file_count, void* user_data)
geniex_download_progress_cb = CFUNCTYPE(c_bool, POINTER(geniex_FileProgress), c_int32, c_void_p)


class geniex_ModelPullInput(Structure):
    _fields_ = [
        # ABI version gate. Must equal ctypes.sizeof(geniex_ModelPullInput)
        # at the call site — the Rust side rejects any other value with
        # GENIEX_ERROR_COMMON_INVALID_INPUT. Our pull() wrapper sets it
        # automatically; external callers using this struct directly must
        # set it themselves.
        ('struct_size', c_uint32),
        ('model_name', c_char_p),
        ('quant', c_char_p),
        ('hub', c_int32),
        ('local_path', c_char_p),
        ('hf_token', c_char_p),
        ('chipset', c_char_p),
        ('display_name', c_char_p),
        ('on_progress', geniex_download_progress_cb),
        ('user_data', c_void_p),
        ('model_type', c_int32),
    ]


class geniex_QuantCandidate(Structure):
    _fields_ = [
        ('quant', c_char_p),
        ('size', c_int64),
    ]


class geniex_ModelQueryOutput(Structure):
    _fields_ = [
        ('model_name', c_char_p),
        ('plugin_id', c_char_p),
        ('model_type', c_int32),
        ('candidates', POINTER(geniex_QuantCandidate)),
        ('candidate_count', c_int32),
    ]


class geniex_ChipsetInfo(Structure):
    _fields_ = [
        ('name', c_char_p),
        ('aliases', POINTER(c_char_p)),
        ('alias_count', c_int32),
    ]


class geniex_ChipsetList(Structure):
    _fields_ = [
        ('chipsets', POINTER(geniex_ChipsetInfo)),
        ('count', c_int32),
    ]


class geniex_HubModelInfo(Structure):
    _fields_ = [
        ('name', c_char_p),
        ('model_type', c_int32),
        ('chipsets', POINTER(c_char_p)),
        ('chipset_count', c_int32),
    ]


class geniex_HubModelList(Structure):
    _fields_ = [
        ('models', POINTER(geniex_HubModelInfo)),
        ('count', c_int32),
    ]
