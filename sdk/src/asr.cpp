// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include <cstring>
#include <memory>

#include "geniex.h"
#include "logging.h"
#include "plugin/IAsr.h"
#include "profile.h"
#include "registry.h"

using namespace geniex;

int32_t geniex_asr_create(const geniex_AsrCreateInput* input, geniex_ASR** out_handle) {
    if (!input || !out_handle) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    GENIEX_LOG_TRACE("{}", input);

    try {
        std::unique_ptr<IAsr> backend(Registry::instance().get<IAsr>(input->plugin_id));
        if (!backend) return GENIEX_ERROR_COMMON_NOT_SUPPORTED;

        int32_t result = backend->create(input);
        if (result == GENIEX_SUCCESS) {
            *out_handle = reinterpret_cast<geniex_ASR*>(backend.release());
        }
        return result;
    } catch (const PluginNotFoundException& e) {
        GENIEX_LOG_ERROR("plugin not found");
        return GENIEX_ERROR_COMMON_PLUGIN_INVALID;
    } catch (const PluginLoadException& e) {
        GENIEX_LOG_ERROR("plugin load error");
        return GENIEX_ERROR_COMMON_PLUGIN_LOAD;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to create ASR: {}", e.what());
        return GENIEX_ERROR_COMMON_MODEL_LOAD;
    }
}

int32_t geniex_asr_destroy(geniex_ASR* handle) {
    GENIEX_LOG_TRACE("destroying asr");

    try {
        auto backend = reinterpret_cast<IAsr*>(handle);
        if (!backend) return GENIEX_ERROR_COMMON_INVALID_INPUT;
        delete backend;
        return GENIEX_SUCCESS;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to destroy ASR: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}

int32_t geniex_asr_transcribe(
    geniex_ASR* handle, const geniex_AsrTranscribeInput* input, geniex_AsrTranscribeOutput* output) {
    if (!input || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    std::memset(output, 0, sizeof(*output));
    GENIEX_LOG_TRACE("{}", input);

    try {
        auto backend = reinterpret_cast<IAsr*>(handle);
        if (!backend) return GENIEX_ERROR_COMMON_INVALID_INPUT;
        int32_t result = backend->transcribe(input, output);
        calculate_profile_data(output->profile_data);
        return result;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to transcribe: {}", e.what());
        return GENIEX_ERROR_ASR_TRANSCRIPTION;
    }
}

int32_t geniex_asr_list_supported_languages(const geniex_ASR* handle,
    const geniex_AsrListSupportedLanguagesInput* input, geniex_AsrListSupportedLanguagesOutput* output) {
    if (!output) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    std::memset(output, 0, sizeof(*output));

    try {
        auto backend = reinterpret_cast<const IAsr*>(handle);
        if (!backend) return GENIEX_ERROR_COMMON_INVALID_INPUT;
        return backend->list_supported_languages(input, output);
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to list ASR languages: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}
