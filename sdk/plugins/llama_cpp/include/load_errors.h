// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "logging.h"

namespace geniex {

// Collects the llama.cpp errors of a load on this thread, and logs them as errors unless the load succeeds.
// They are otherwise only warnings, which the default log level hides.
class LoadErrors {
   public:
    LoadErrors() { active_ = this; }
    ~LoadErrors() {
        active_ = nullptr;
        for (const auto& line : lines_) GENIEX_LOG_ERROR("{}", line);
    }
    LoadErrors(const LoadErrors&)            = delete;
    LoadErrors& operator=(const LoadErrors&) = delete;

    void succeeded() { lines_.clear(); }

    static void add(std::string_view line) {
        if (active_) active_->lines_.emplace_back(line);
    }

   private:
    std::vector<std::string>               lines_;
    static inline thread_local LoadErrors* active_ = nullptr;
};

}  // namespace geniex
