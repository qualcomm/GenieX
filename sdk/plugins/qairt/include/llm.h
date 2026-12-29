// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "llm/llm_spec_loader.h"  // ParsedSamplerConfig
#include "pipeline/llm_pipeline.h"
#include "plugin/ILlm.h"

namespace geniex {

class QairtLlm : public ILlm {
    std::unique_ptr<LLMPipeline> pipeline_;

    // Bundle's `dialog.sampler` defaults; parsed once at create().
    ParsedSamplerConfig bundle_sampler_;

    // Bundle's `genie.chat_template.default_system_prompt`.
    std::string default_system_prompt_;

    // Full-history chat prompts must start from a fresh cache when generated.
    std::string              pending_chat_prompt_;
    std::vector<ChatMessage> pending_messages_;
    ApplyChatTemplateOptions pending_options_;

   public:
    virtual ~QairtLlm() override;

    virtual int32_t create(const geniex_LlmCreateInput*) override;

    virtual int32_t reset() override;

    virtual int32_t save_kv_cache(const geniex_KvCacheSaveInput*, geniex_KvCacheSaveOutput*) override;
    virtual int32_t load_kv_cache(const geniex_KvCacheLoadInput*, geniex_KvCacheLoadOutput*) override;

    virtual int32_t apply_chat_template(
        const geniex_LlmApplyChatTemplateInput*, geniex_LlmApplyChatTemplateOutput*) override;

    virtual int32_t generate(const geniex_LlmGenerateInput*, geniex_LlmGenerateOutput*) override;

    virtual int32_t get_model_info(geniex_LlmModelInfo*) override;

    virtual int32_t forward_logits(const geniex_LlmForwardLogitsInput*, geniex_LlmForwardLogitsOutput*) override;
};

}  // namespace geniex
