// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "geniex.h"

namespace geniex {

class IAsr {
   public:
    virtual ~IAsr() = default;

    virtual int32_t create(const geniex_AsrCreateInput* input) = 0;

    virtual int32_t transcribe(const geniex_AsrTranscribeInput* input, geniex_AsrTranscribeOutput* output) = 0;

    virtual int32_t list_supported_languages(
        const geniex_AsrListSupportedLanguagesInput* input, geniex_AsrListSupportedLanguagesOutput* output) const = 0;
};

}  // namespace geniex
