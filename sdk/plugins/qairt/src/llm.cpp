// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "llm.h"
#include <algorithm>
#include <thread>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define portable_strdup _strdup
#else
#define portable_strdup strdup
#endif

#include "chat_message_utils.h"
#include "dispatch.h"               // provided by geniex-qairt/models/
#include "geniex-proc/tokenizer.h"  // ApplyChatTemplateOptions
#include "geniex-proc/types.h"      // ChatMessage, Role
#include "llm/llm_spec_loader.h"    // parseGenieSamplerConfig
#include "llm/token_generator.h"    // UnsupportedOperationError
#include "logging.h"
#include "metadata_utils.h"
#include "pipeline/llm_pipeline.h"
#include "power_mode_utils.h"
#include "qnn_runtime_utils.h"
#include "sampler_config_utils.h"
#include "types.h"

namespace fs = std::filesystem;

namespace geniex {

namespace {
constexpr const char* kDefaultSystemPrompt = "You are a helpful AI assistant.";

unsigned resolveDecodeWorkerCount(int32_t requested_threads, size_t shard_count) {
    unsigned workers = requested_threads > 0 ? static_cast<unsigned>(requested_threads)
                                         : std::thread::hardware_concurrency();
    if (workers == 0) workers = 1;
    return std::min(workers, std::max(1u, static_cast<unsigned>(shard_count)));
}
}  // namespace

QairtLlm::~QairtLlm() = default;

int32_t QairtLlm::create(const geniex_LlmCreateInput* input) {
    if (!input || !input->model_path) {
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    // Reject llama.cpp-only parameters that have no meaning in the QAIRT plugin
    if (input->config.n_gpu_layers != 0) {
        GENIEX_LOG_ERROR("--ngl (n_gpu_layers) is not supported by the qairt plugin");
        return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
    }
    if (input->config.n_ctx != 0) {
        GENIEX_LOG_ERROR("--nctx (n_ctx) is not supported by the qairt plugin");
        return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
    }

    // Parse model_path to get model directory
    fs::path model_path(input->model_path);
    fs::path model_dir = model_path.parent_path();

    const auto chat_template_metadata = qairt::read_chat_template_metadata(model_dir);
    default_system_prompt_            = chat_template_metadata.default_system_prompt;
    if (default_system_prompt_.empty()) default_system_prompt_ = kDefaultSystemPrompt;
    bundle_sampler_ = parseGenieSamplerConfig(model_dir);

    QnnRuntimeConfig runtime_cfg = qairt::runtime::make_qnn_runtime_config(model_dir);

    // Bundle layout comes from the QAIRT core: `modelConfigFromDirectory` reads
    // genie_config.json's `dialog.engine.model.binary.ctx-bins` and takes only
    // those files, in order, as context-binary shards. Do not glob `*.bin` —
    // bundles also ship CPU-side payloads as `.bin` (e.g. Gemma4's embedding
    // LUTs), which QNN cannot deserialize as context binaries.
    ModelConfig model_cfg{};
    try {
        model_cfg = modelConfigFromDirectory(model_dir);
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("Failed to resolve QAIRT bundle layout in {}: {}", model_dir.string(), e.what());
        return GENIEX_ERROR_COMMON_FILE_NOT_FOUND;
    }
    qairt::apply_power_mode(input->config.power_mode, model_cfg);
    qairt::runtime::apply_optrace_config(model_cfg);

    // Keep CPU-side KV writes parallel with HTP execution. --threads remains an
    // explicit override; its default (0) uses the host’s available workers.
    model_cfg.n_decode_workers =
        resolveDecodeWorkerCount(input->config.n_threads, model_cfg.model_paths.size());
    GENIEX_LOG_INFO(
        "QAIRT decode workers: {} (requested threads={}, model shards={})",
        model_cfg.n_decode_workers,
        input->config.n_threads,
        model_cfg.model_paths.size());

    GENIEX_LOG_DEBUG("Found {} model shards in {}", model_cfg.model_paths.size(), model_dir.string());

    // Tokenizer path: an explicit caller override wins over the bundle's own.
    if (input->tokenizer_path && input->tokenizer_path[0] != '\0') {
        model_cfg.tokenizer_path = input->tokenizer_path;
    }
    if (model_cfg.tokenizer_path.empty()) {
        GENIEX_LOG_ERROR("tokenizer.json not found in: {}", model_dir.string());
        return GENIEX_ERROR_COMMON_FILE_NOT_FOUND;
    }

    // Embedding table (optional - AI Hub models do embedding on-device). Keep the one genie_config.json
    // declared (`dialog.embedding.lut-path`); fall back to the legacy file names only when it declared none.
    if (!model_cfg.embedding_path) {
        model_cfg.embedding_path = qairt::runtime::find_optional_file(model_dir, "embedding_weights.raw");
    }
    if (!model_cfg.embedding_path) {
        model_cfg.embedding_path = qairt::runtime::find_optional_file(model_dir, "embed_tokens.npy");
    }

    // Forecast-prefix KV cache only needed for SSD models; non-SSD models leave this nullopt.
    model_cfg.forecast_prefix_path =
        qairt::runtime::find_optional_file(model_dir, "forecast-prefix/kv-cache.primary.qnn-htp");

    // Create LLMPipeline via the model_id-driven dispatcher
    auto pipe = makeLLMPipeline(runtime_cfg, model_cfg);
    if (!pipe) {
        GENIEX_LOG_ERROR("Failed to create QAIRT LLM pipeline from bundle: {}", model_dir.string());
        return GENIEX_ERROR_COMMON_MODEL_LOAD;
    }
    pipeline_ = std::make_unique<LLMPipeline>(std::move(*pipe));
    pending_chat_prompt_.clear();

    GENIEX_LOG_DEBUG("QAIRT LLM created successfully from bundle: {}", model_dir.string());
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::reset() {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    pipeline_->reset();
    pending_chat_prompt_.clear();
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::save_kv_cache(const geniex_KvCacheSaveInput* input, geniex_KvCacheSaveOutput*) {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!input || !input->path) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    try {
        pipeline_->saveKVCache(input->path);
    } catch (const UnsupportedOperationError& e) {
        GENIEX_LOG_ERROR("QAIRT save_kv_cache: {}", e.what());
        return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
    }
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::load_kv_cache(const geniex_KvCacheLoadInput* input, geniex_KvCacheLoadOutput*) {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!input || !input->path) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    try {
        pipeline_->loadKVCache(input->path);
    } catch (const UnsupportedOperationError& e) {
        GENIEX_LOG_ERROR("QAIRT load_kv_cache: {}", e.what());
        return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
    }
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::apply_chat_template(
    const geniex_LlmApplyChatTemplateInput* input, geniex_LlmApplyChatTemplateOutput* output) {
    if (output) {
        output->formatted_text        = nullptr;
        output->chat_template_grammar = {};
    }
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!input || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    if (!input->messages || input->message_count <= 0) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    // Copy the FFI message array into the typed shape the new stateless
    // applyChatTemplate() expects. reasoning_content has no FFI field yet and
    // stays default-empty.
    std::vector<ChatMessage> messages;
    messages.reserve(static_cast<std::size_t>(input->message_count) + 1);
    bool has_system = false;
    for (int32_t i = 0; i < input->message_count; ++i) {
        const auto& m = input->messages[i];
        if (!m.role) {
            GENIEX_LOG_ERROR("messages[{}] has null role", i);
            return GENIEX_ERROR_COMMON_INVALID_INPUT;
        }
        ChatMessage out;
        if (std::strcmp(m.role, "system") == 0) {
            out.role   = Role::System;
            has_system = true;
        } else if (std::strcmp(m.role, "user") == 0)
            out.role = Role::User;
        else if (std::strcmp(m.role, "assistant") == 0)
            out.role = Role::Assistant;
        else if (std::strcmp(m.role, "tool") == 0)
            out.role = Role::Tool;
        else {
            GENIEX_LOG_ERROR("messages[{}] has unknown role: {}", i, m.role);
            return GENIEX_ERROR_COMMON_INVALID_INPUT;
        }
        if (m.content) out.content = m.content;
        qairt::apply_tool_fields(out, m.tool_calls, m.tool_call_count, m.tool_call_id, m.tool_name);
        messages.push_back(std::move(out));
    }
    if (!has_system && !default_system_prompt_.empty()) {
        ChatMessage sys;
        sys.role    = Role::System;
        sys.content = default_system_prompt_;
        messages.insert(messages.begin(), std::move(sys));
    }

    ApplyChatTemplateOptions opts;
    if (input->tools && input->tools[0] != '\0') {
        opts.tools_json = input->tools;
    }
    opts.enable_thinking = input->enable_thinking;

    std::string formatted;
    try {
        formatted = pipeline_->applyChatTemplate(messages, opts);
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("applyChatTemplate failed: {}", e.what());
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    output->formatted_text = portable_strdup(formatted.c_str());
    if (!output->formatted_text) return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
    pending_chat_prompt_ = std::move(formatted);

    return GENIEX_SUCCESS;
}

int32_t QairtLlm::generate(const geniex_LlmGenerateInput* input, geniex_LlmGenerateOutput* output) {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!input || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    bool has_input_embd = input->input_embd != nullptr && input->input_embd_count > 0;
    bool has_input_ids  = input->input_ids != nullptr && input->input_ids_count > 0;

    if (has_input_embd) {
        if (!pipeline_->supportsInputEmbeddings()) {
            GENIEX_LOG_ERROR("input_embd is not supported by this QAIRT bundle (first shard embeds on-device)");
            return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
        }
        if (static_cast<size_t>(input->input_embd_dim) != pipeline_->hiddenSize()) {
            GENIEX_LOG_ERROR("input_embd_dim ({}) does not match model's expected embedding width ({})",
                input->input_embd_dim,
                pipeline_->hiddenSize());
            return GENIEX_ERROR_COMMON_INVALID_INPUT;
        }
    }

    if (!has_input_embd && !has_input_ids && !input->prompt_utf8) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    // Map geniex_GenerationConfig -> geniex::GenerationConfig
    GenerationConfig gen_cfg{};
    if (input->config) {
        gen_cfg.max_tokens = input->config->max_tokens > 0 ? input->config->max_tokens : 512;
        qairt::apply_sampler_config(input->config->sampler_config, gen_cfg, bundle_sampler_);
        if (input->config->sampler_config && input->config->sampler_config->ignore_eos) {
            GENIEX_LOG_WARN("ignore_eos is not supported by the QAIRT plugin; EOS still ends generation");
        }

        // Stop sequences are handled natively by the pipeline's generateTokens
        // (byte-level matching across tokens, mirroring llama_cpp).
        gen_cfg.stop_sequences.clear();
        if (input->config->stop && input->config->stop_count > 0) {
            gen_cfg.stop_sequences.reserve(static_cast<std::size_t>(input->config->stop_count));
            for (int32_t i = 0; i < input->config->stop_count; ++i) {
                if (input->config->stop[i]) {
                    gen_cfg.stop_sequences.emplace_back(input->config->stop[i]);
                }
            }
        }

        // Opt-in ring-buffer context eviction. llama_cpp
        // ignores this field (it always context-shifts).
        gen_cfg.sliding_window = input->config->sliding_window;
        if (input->config->sliding_window_n_keep > 0) {
            gen_cfg.sliding_window_n_keep = input->config->sliding_window_n_keep;
        }
    }

    // Wrap token callback
    std::function<bool(const char*)> on_token_fn;
    if (input->on_token) {
        auto cb     = input->on_token;
        auto ud     = input->user_data;
        on_token_fn = [cb, ud](const char* token) -> bool { return cb(token, ud); };
    }

    GenerateResult result;
    if (has_input_embd) {
        const size_t n_floats =
            static_cast<size_t>(input->input_embd_count) * static_cast<size_t>(input->input_embd_dim);
        result = pipeline_->generateFromEmbeddings(
            std::vector<float>(input->input_embd, input->input_embd + n_floats), gen_cfg, on_token_fn);
    } else if (has_input_ids) {
        std::vector<int32_t> input_ids(input->input_ids, input->input_ids + input->input_ids_count);
        result = pipeline_->generate(input_ids, gen_cfg, on_token_fn);
    } else {
        // The rendered history includes assistant delimiters and may omit old thinking traces,
        // so it cannot safely be appended to the previous generation's cached token sequence.
        if (!pending_chat_prompt_.empty() && pending_chat_prompt_ == input->prompt_utf8) {
            pipeline_->reset();
        }
        result = pipeline_->generate(input->prompt_utf8, gen_cfg, on_token_fn);
    }
    pending_chat_prompt_.clear();

    // Map result to output
    output->full_text = portable_strdup(result.full_text.c_str());
    if (!output->full_text) return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;

    // Profile data (convert ms -> us)
    output->profile_data.ttft             = static_cast<int64_t>(result.ttft_ms * 1000.0);
    output->profile_data.media_time       = 0;                          // text-only
    output->profile_data.prompt_time      = output->profile_data.ttft;  // approximate
    output->profile_data.decode_time      = static_cast<int64_t>(result.decode_ms * 1000.0);
    output->profile_data.prompt_tokens    = result.prompt_tokens;
    output->profile_data.generated_tokens = result.generated_tokens;
    output->profile_data.prefill_speed =
        result.prompt_tokens > 0 && result.ttft_ms > 0.0 ? result.prompt_tokens / (result.ttft_ms / 1000.0) : 0.0;
    output->profile_data.decoding_speed = result.tokens_per_second;

    // Stop Reason
    if (result.stop_reason == "user") {
        output->profile_data.stop_reason = "user";
    } else if (result.stop_reason == "length") {
        output->profile_data.stop_reason = "length";
    } else if (result.stop_reason == "stop_sequence") {
        output->profile_data.stop_reason = "stop_sequence";
    } else if (result.stop_reason == "context_length") {
        output->profile_data.stop_reason = "length";
        GENIEX_LOG_WARN("QAIRT generate: context length exceeded (partial result populated)");
        return GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH;
    } else if (result.stop_reason == "prompt_too_long") {
        output->profile_data.stop_reason = "length";
        GENIEX_LOG_WARN("QAIRT generate: prompt exceeds max context length");
        return GENIEX_ERROR_LLM_GENERATION_PROMPT_TOO_LONG;
    } else if (result.stop_reason == "error") {
        output->profile_data.stop_reason = "eos";
        GENIEX_LOG_ERROR("QAIRT generate failed during prompt processing (empty result)");
        return GENIEX_ERROR_LLM_GENERATION_FAILED;
    } else {
        output->profile_data.stop_reason = "eos";
    }
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::get_model_info(geniex_LlmModelInfo* output) {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!output) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    const size_t vocab_size = pipeline_->vocabSize();
    if (vocab_size == 0) return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;

    output->vocab_size = static_cast<int32_t>(vocab_size);
    output->bos_token  = pipeline_->bosTokenId();
    output->add_bos    = output->bos_token >= 0 ? 1 : 0;
    output->embd_dim   = pipeline_->supportsInputEmbeddings() ? static_cast<int32_t>(pipeline_->hiddenSize()) : 0;
    return GENIEX_SUCCESS;
}

int32_t QairtLlm::forward_logits(const geniex_LlmForwardLogitsInput* input, geniex_LlmForwardLogitsOutput* output) {
    if (!pipeline_) return GENIEX_ERROR_COMMON_NOT_INITIALIZED;
    if (!input || !output) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    const bool has_input_ids = input->input_ids && input->input_ids_count > 0;
    if (!has_input_ids && !input->prompt_utf8) return GENIEX_ERROR_COMMON_INVALID_INPUT;

    std::vector<float> logits;
    try {
        if (has_input_ids) {
            std::vector<int32_t> input_ids(input->input_ids, input->input_ids + input->input_ids_count);
            logits = pipeline_->forwardLogits(input_ids, input->all_positions);
        } else {
            logits = pipeline_->forwardLogitsFromText(input->prompt_utf8, input->all_positions);
        }
    } catch (const UnsupportedOperationError& e) {
        GENIEX_LOG_ERROR("QAIRT forward_logits: {}", e.what());
        return GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED;
    } catch (const ContextLengthExceededError& e) {
        GENIEX_LOG_WARN("QAIRT forward_logits: context length exceeded: {}", e.what());
        return GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH;
    } catch (const std::invalid_argument& e) {
        GENIEX_LOG_ERROR("QAIRT forward_logits: invalid input: {}", e.what());
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    const size_t vocab_size = pipeline_->vocabSize();
    if (vocab_size == 0 || logits.empty()) return GENIEX_ERROR_LLM_GENERATION_FAILED;

    // malloc so the caller can release with geniex_free() (which calls free()).
    float* buf = static_cast<float*>(std::malloc(logits.size() * sizeof(float)));
    if (!buf) return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
    std::memcpy(buf, logits.data(), logits.size() * sizeof(float));

    output->logits     = buf;
    output->vocab_size = static_cast<int32_t>(vocab_size);
    output->n_rows     = static_cast<int32_t>(logits.size() / vocab_size);
    return GENIEX_SUCCESS;
}

}  // namespace geniex
