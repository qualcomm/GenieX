// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "asr.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "audio.h"
#include "common.h"
#include "ggml-backend.h"
#include "logging.h"
#include "params.h"
#include "whisper.h"

namespace geniex {

namespace {

constexpr int32_t kDefaultBeamSize = 5;

char* dup_string(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out) std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

// whisper picks its accelerator by index among the GPU / IGPU devices of the ggml registry (HTP registers as GPU).
bool select_whisper_device(const char* device_id, int n_gpu_layers, whisper_context_params& cparams) {
    cparams.use_gpu = false;
    if (classify_device(device_id, n_gpu_layers) == Device::CPU) return true;

    ggml_backend_dev_t target = nullptr;
    if (device_id && device_id[0] != '\0') {
        const std::string id(device_id);
        target = ggml_backend_dev_by_name(id.substr(0, id.find(',')).c_str());
        if (!target) {
            GENIEX_LOG_ERROR("ASR device '{}' not found", device_id);
            return false;
        }
    }

    int gpu_index = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev  = ggml_backend_dev_get(i);
        const auto         type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        const bool match = target ? dev == target : std::strncmp(ggml_backend_dev_name(dev), "HTP", 3) == 0;
        if (match) {
            cparams.use_gpu    = true;
            cparams.gpu_device = gpu_index;
            GENIEX_LOG_INFO("ASR device: {}", ggml_backend_dev_name(dev));
            return true;
        }
        ++gpu_index;
    }

    if (target) {
        GENIEX_LOG_ERROR("ASR device '{}' is not an accelerator", device_id);
        return false;
    }
    GENIEX_LOG_WARN("no NPU found, running ASR on CPU");
    return true;
}

}  // namespace

LlamaAsr::~LlamaAsr() {
    if (ctx) whisper_free(ctx);
}

int32_t LlamaAsr::create(const geniex_AsrCreateInput* input) {
    if (!input || !input->model_path) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    whisper_context_params cparams = whisper_context_default_params();
    cparams.flash_attn             = true;
    if (!select_whisper_device(input->device_id, input->config.n_gpu_layers, cparams)) {
        return GENIEX_ERROR_COMMON_INVALID_DEVICE;
    }

    if (htp::htp_backend_present()) {
        if (cparams.use_gpu) htp::set_power_mode(input->config.power_mode);
        htp::reacquire_before_load();
        htp_guard_.mark_htp();
    }

    ctx = whisper_init_from_file_with_params(input->model_path, cparams);
    if (!ctx) return GENIEX_ERROR_COMMON_MODEL_LOAD;

    n_threads = input->config.n_threads > 0 ? input->config.n_threads : common_cpu_get_num_math();
    return GENIEX_SUCCESS;
}

int32_t LlamaAsr::transcribe(const geniex_AsrTranscribeInput* input, geniex_AsrTranscribeOutput* output) {
    if (!ctx || !input || !input->audio_path || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    const char* timestamps = input->config && input->config->timestamps ? input->config->timestamps : "none";
    const bool  word       = std::strcmp(timestamps, "word") == 0;
    const bool  units      = word || std::strcmp(timestamps, "segment") == 0;
    if (!units && std::strcmp(timestamps, "none") != 0) {
        GENIEX_LOG_ERROR("unknown timestamps mode '{}'", timestamps);
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    const char* language = input->language && input->language[0] != '\0' ? input->language : "auto";
    const bool  detect   = std::strcmp(language, "auto") == 0;
    if (!detect && whisper_lang_id(language) < 0) return GENIEX_ERROR_ASR_LANGUAGE;
    if (!whisper_is_multilingual(ctx)) {
        if (!detect && std::strcmp(language, "en") != 0) return GENIEX_ERROR_ASR_LANGUAGE;
        language = "en";
    }

    std::vector<float> pcm;
    if (const int32_t rc = decode_audio_file(input->audio_path, WHISPER_SAMPLE_RATE, pcm); rc != GENIEX_SUCCESS) {
        GENIEX_LOG_ERROR("failed to decode audio '{}'", input->audio_path);
        return rc;
    }

    const int32_t beam_size =
        input->config && input->config->beam_size > 0 ? input->config->beam_size : kDefaultBeamSize;
    whisper_full_params p =
        whisper_full_default_params(beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    p.n_threads             = n_threads;
    p.language              = language;
    p.beam_search.beam_size = beam_size;
    p.token_timestamps      = word;
    p.split_on_word         = word;
    p.max_len               = word ? 1 : 0;
    p.print_progress        = false;
    p.print_realtime        = false;
    p.print_timestamps      = false;
    p.print_special         = false;

    const auto t0 = std::chrono::steady_clock::now();
    if (whisper_full(ctx, p, pcm.data(), static_cast<int>(pcm.size())) != 0) return GENIEX_ERROR_ASR_TRANSCRIPTION;
    output->profile_data.decode_time =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();

    const int                n_segments = whisper_full_n_segments(ctx);
    const whisper_token      eot        = whisper_token_eot(ctx);
    std::string              transcript;
    std::vector<std::string> texts;
    std::vector<float>       stamps;
    std::vector<float>       scores;
    int64_t                  n_tokens = 0;
    for (int i = 0; i < n_segments; ++i) {
        const std::string text = whisper_full_get_segment_text(ctx, i);
        transcript += text;

        std::vector<float> probs;
        for (int j = 0; j < whisper_full_n_tokens(ctx, i); ++j) {
            if (whisper_full_get_token_id(ctx, i, j) < eot) probs.push_back(whisper_full_get_token_p(ctx, i, j));
        }
        n_tokens += static_cast<int64_t>(probs.size());

        if (!units || text.find_first_not_of(' ') == std::string::npos) continue;
        texts.push_back(text.substr(text.find_first_not_of(' ')));
        stamps.push_back(whisper_full_get_segment_t0(ctx, i) / 100.0f);
        stamps.push_back(whisper_full_get_segment_t1(ctx, i) / 100.0f);
        scores.push_back(probs.empty()
                             ? 0.0f
                             : std::accumulate(probs.begin(), probs.end(), 0.0f) / static_cast<float>(probs.size()));
    }
    output->profile_data.generated_tokens = n_tokens;
    output->profile_data.stop_reason      = "eos";

    const size_t start        = transcript.find_first_not_of(' ');
    output->result.transcript = dup_string(start == std::string::npos ? "" : transcript.substr(start));

    const int32_t n = static_cast<int32_t>(texts.size());
    if (n > 0) {
        output->result.unit_texts        = static_cast<char**>(std::malloc(n * sizeof(char*)));
        output->result.timestamps        = static_cast<float*>(std::malloc(2 * n * sizeof(float)));
        output->result.confidence_scores = static_cast<float*>(std::malloc(n * sizeof(float)));
        if (!output->result.unit_texts || !output->result.timestamps || !output->result.confidence_scores) {
            return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
        }
        for (int32_t i = 0; i < n; ++i) output->result.unit_texts[i] = dup_string(texts[i]);
        std::memcpy(output->result.timestamps, stamps.data(), 2 * n * sizeof(float));
        std::memcpy(output->result.confidence_scores, scores.data(), n * sizeof(float));
        output->result.unit_count = n;
    }
    return output->result.transcript ? GENIEX_SUCCESS : GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
}

int32_t LlamaAsr::list_supported_languages(
    const geniex_AsrListSupportedLanguagesInput*, geniex_AsrListSupportedLanguagesOutput* output) const {
    if (!ctx || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    const int32_t n        = whisper_is_multilingual(ctx) ? whisper_lang_max_id() + 1 : 1;
    output->language_codes = static_cast<const char**>(std::malloc(n * sizeof(const char*)));
    if (!output->language_codes) return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
    for (int32_t i = 0; i < n; ++i) output->language_codes[i] = n == 1 ? "en" : whisper_lang_str(i);
    output->language_count = n;
    return GENIEX_SUCCESS;
}

}  // namespace geniex
