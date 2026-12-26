// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "common.h"
#include "decision.h"
#include "htp_session.h"
#include "llama.h"
#include "params.h"
#include "plugin/ILlm.h"
#include "profiler.h"
#include "sampling.h"
#include "speculative.h"
#include "threadpool.h"

namespace geniex {

class LlamaLlm : public ILlm {
    llama_model*               model   = nullptr;
    llama_context*             ctx     = nullptr;
    common_sampler*            sampler = nullptr;
    Threadpools                pools_;
    std::optional<std::string> chat_template_str = std::nullopt;

    // Speculative decoding. spec is non-null when enabled; draft_model/draft_ctx
    // are null for self-speculative (ngram-*) types that need no draft model.
    llama_model*        draft_model = nullptr;
    llama_context*      draft_ctx   = nullptr;
    common_speculative* spec        = nullptr;
    int32_t             spec_n_max  = 0;

    int                      n_past_global = 0;   // tokens in the prompt history, including shifted-out ones
    int                      n_past        = 0;   // KV positions in use, for context shifting
    int                      n_discarded   = 0;   // tokens context shifts dropped since reset
    std::vector<llama_token> past_prompt_tokens;  // for prefix match
    uint32_t                 n_outputs_max = 0;   // logits rows a decode may request (0 = n_batch)

    // Context checkpoints. A hybrid or recurrent model's state can't be cut back to an earlier token, so a
    // prompt that departs from the cache would otherwise be read again from the start. Prefill saves that
    // state shortly before each prompt's end, and a departing prompt restores the newest checkpoint at or
    // before the point where it departs.
    struct ContextCheckpoint {
        int32_t              n_tokens = 0;  // prompt tokens the saved state covers
        common_state_data    tgt;           // ctx's state that seq_rm can't cut back
        common_state_data    dft;           // the same for draft_ctx, when drafting
        std::vector<uint8_t> spec;          // the speculator's own state, if it keeps any
    };
    bool                           use_checkpoints = false;
    std::vector<ContextCheckpoint> checkpoints;  // in ascending n_tokens

    // Tracks whether this instance pinned an HTP session; releases on last handoff.
    htp::SessionGuard htp_guard_;

   public:
    virtual ~LlamaLlm() override;

    virtual int32_t create(const geniex_LlmCreateInput*) override;

    virtual int32_t reset() override;

    virtual int32_t save_kv_cache(const geniex_KvCacheSaveInput*, geniex_KvCacheSaveOutput*) override;
    virtual int32_t load_kv_cache(const geniex_KvCacheLoadInput*, geniex_KvCacheLoadOutput*) override;

    virtual int32_t apply_chat_template(
        const geniex_LlmApplyChatTemplateInput*, geniex_LlmApplyChatTemplateOutput*) override;

    virtual int32_t generate(const geniex_LlmGenerateInput*, geniex_LlmGenerateOutput*) override;

    virtual int32_t get_model_info(geniex_LlmModelInfo*) override;

    virtual int32_t forward_logits(const geniex_LlmForwardLogitsInput*, geniex_LlmForwardLogitsOutput*) override;

    virtual int32_t decide(const geniex_DecideInput*, geniex_DecideOutput*) override;

   private:
    void set_sampler(const geniex_SamplerConfig* cfg);

    void    save_checkpoint();
    int32_t restore_checkpoint(int32_t match_len);
    void    drop_checkpoints_after(int32_t n_tokens);

    int32_t setup_speculative(
        const geniex_ModelConfig& config, Device device, const char* device_id, common_params_speculative& spar);
    void    teardown_speculative();
    int32_t decode_speculative(const geniex_GenerationConfig& cfg, const std::vector<llama_token>& prompt_ids,
        const std::function<bool(llama_token)>& emit, const std::function<int()>& n_generated,
        ::common::Profiler& profiler);
};

}  // namespace geniex
