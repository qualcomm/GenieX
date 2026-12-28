// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "htp_session.h"
#include "plugin/IAsr.h"

struct whisper_context;

namespace geniex {

class LlamaAsr : public IAsr {
    whisper_context*  ctx       = nullptr;
    int32_t           n_threads = 0;
    htp::SessionGuard htp_guard_;

   public:
    ~LlamaAsr() override;

    int32_t create(const geniex_AsrCreateInput* input) override;

    int32_t transcribe(const geniex_AsrTranscribeInput* input, geniex_AsrTranscribeOutput* output) override;

    int32_t list_supported_languages(const geniex_AsrListSupportedLanguagesInput* input,
        geniex_AsrListSupportedLanguagesOutput*                                   output) const override;
};

}  // namespace geniex
