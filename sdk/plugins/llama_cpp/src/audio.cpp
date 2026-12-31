// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "audio.h"

#include "geniex.h"

#if defined(_WIN32)
#include <windows.h>

#include <string>
#endif

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_API static
#include "miniaudio/miniaudio.h"

namespace geniex {

int32_t decode_audio_file(const char* path, int sample_rate, std::vector<float>& pcm) {
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, static_cast<ma_uint32>(sample_rate));
    ma_decoder        decoder;
#if defined(_WIN32)
    const int    n = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    std::wstring wpath(n > 0 ? n : 0, L'\0');
    if (n <= 0 || MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), n) != n) {
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }
    const ma_result res = ma_decoder_init_file_w(wpath.c_str(), &config, &decoder);
#else
    const ma_result res = ma_decoder_init_file(path, &config, &decoder);
#endif
    if (res == MA_DOES_NOT_EXIST) return GENIEX_ERROR_COMMON_FILE_NOT_FOUND;
    if (res != MA_SUCCESS) return GENIEX_ERROR_ASR_AUDIO_FORMAT;

    ma_uint64 frames = 0;
    bool      ok     = ma_decoder_get_length_in_pcm_frames(&decoder, &frames) == MA_SUCCESS && frames > 0;
    if (ok) {
        pcm.resize(frames);
        ma_uint64 read = 0;
        ok             = ma_decoder_read_pcm_frames(&decoder, pcm.data(), frames, &read) == MA_SUCCESS && read > 0;
        pcm.resize(read);
    }
    ma_decoder_uninit(&decoder);
    return ok ? GENIEX_SUCCESS : GENIEX_ERROR_ASR_AUDIO_FORMAT;
}

}  // namespace geniex
