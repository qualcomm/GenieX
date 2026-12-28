// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <vector>

namespace geniex {

// Decodes a WAV / MP3 / FLAC file to mono f32 PCM resampled to sample_rate; returns a geniex_ErrorCode.
int32_t decode_audio_file(const char* path, int sample_rate, std::vector<float>& pcm);

}  // namespace geniex
