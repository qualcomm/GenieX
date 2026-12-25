// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "geniex.h"

namespace common {

// Finds stop sequences in streamed text, including ones split across tokens.
class StopMatcher {
   public:
    explicit StopMatcher(const geniex_GenerationConfig& cfg) {
        for (int i = 0; i < cfg.stop_count; ++i) {
            if (cfg.stop[i] && *cfg.stop[i]) stops_.emplace_back(cfg.stop[i]);
        }
    }

    // Adds piece and moves the text that is safe to emit into out. Returns true on a match; out then ends before it.
    bool push(const char* piece, std::string& out) {
        held_ += piece;
        size_t match = std::string::npos;
        size_t keep  = 0;  // longest tail that may still become a stop sequence
        for (const auto& s : stops_) {
            match = std::min(match, held_.find(s));
            for (size_t n = std::min(s.size() - 1, held_.size()); n > keep; --n) {
                if (held_.compare(held_.size() - n, n, s, 0, n) == 0) keep = n;
            }
        }
        const bool matched = match != std::string::npos;
        out                = held_.substr(0, matched ? match : held_.size() - keep);
        held_.erase(0, matched ? std::string::npos : out.size());
        return matched;
    }

    // Returns the text still held back once generation ends without a match.
    std::string flush() { return std::exchange(held_, {}); }

   private:
    std::vector<std::string> stops_;
    std::string              held_;
};

}  // namespace common
