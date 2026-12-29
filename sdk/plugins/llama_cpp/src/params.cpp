// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "params.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common.h"
#include "geniex_model.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "logging.h"
#include "speculative.h"
#include "threadpool.h"

namespace geniex {

// Platform

enum class Platform { Linux, Windows, Android };

constexpr Platform kHostPlatform =
#if defined(__ANDROID__)
    Platform::Android;
#elif defined(_WIN32)
    Platform::Windows;
#else
    Platform::Linux;
#endif

// Device

Device classify_device(const char* device_id, int n_gpu_layers) {
    if (n_gpu_layers == 0) return Device::CPU;                   // <0 means "all layers" to llama.cpp
    if (!device_id || device_id[0] == '\0') return Device::NPU;  // HYBRID treat as NPU
    const std::string id(device_id);
    if (id.rfind("GPU", 0) == 0) return Device::GPU;
    if (id.rfind("HTP", 0) == 0) return Device::NPU;
    return Device::CPU;  // UNKOWN treat as CPU
}

int resolve_n_threads(int requested, Device device, int cap = 0) {
    if (requested > 0) return requested;
    int n = common_cpu_get_num_math();
    // ggml's threads spin until the slowest one arrives, so on a full Windows CPU one busy program stalls them all.
    if (kHostPlatform == Platform::Windows && device == Device::CPU) n = std::max(1, n - std::max(1, n / 8));
    return cap > 0 ? std::min(n, cap) : n;
}

namespace {

template <typename E>
using ModeNames = std::pair<std::string_view, E>;

constexpr ModeNames<llama_load_mode> kLoadModes[] = {
    {"none", LLAMA_LOAD_MODE_NONE},
    {"mmap", LLAMA_LOAD_MODE_MMAP},
    {"mlock", LLAMA_LOAD_MODE_MLOCK},
    {"mmap+mlock", LLAMA_LOAD_MODE_MMAP_MLOCK},
    {"dio", LLAMA_LOAD_MODE_DIRECT_IO},
    {"auto", LLAMA_LOAD_MODE_AUTO},
};

constexpr ModeNames<llama_lazy_mode> kLazyModes[] = {
    {"off", LLAMA_LAZY_MODE_OFF},
    {"auto", LLAMA_LAZY_MODE_AUTO},
    {"on", LLAMA_LAZY_MODE_ON},
};

// Leaves *mode untouched when name is NULL or empty; false when name is not in modes.
template <typename E, size_t N>
bool parse_mode(const ModeNames<E> (&modes)[N], const char* name, E* mode) {
    if (!name || name[0] == '\0') return true;
    for (const auto& [key, value] : modes) {
        if (key == name) {
            *mode = value;
            return true;
        }
    }
    return false;
}

}  // namespace

std::optional<llama_model_params> build_model_params(const geniex_ModelConfig& config, Device device) {
    static const bool mmap_matrix[3][3] = {
        {true, false, false},  // Linux
        {true, false, false},  // Windows
        {false, false, false}  // Android
    };

    bool use_mmap = mmap_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];

    llama_model_params mpar = llama_model_default_params();
    mpar.load_mode          = use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mpar.n_gpu_layers       = config.n_gpu_layers;
    mpar.use_extra_bufts    = !config.no_repack;
    if (!parse_mode(kLoadModes, config.load_mode, &mpar.load_mode)) {
        GENIEX_LOG_ERROR("unrecognized load_mode: '{}' (none, mmap, mlock, mmap+mlock, dio, auto)", config.load_mode);
        return std::nullopt;
    }
    if (!parse_mode(kLazyModes, config.lazy_mode, &mpar.lazy_mode)) {
        GENIEX_LOG_ERROR("unrecognized lazy_mode: '{}' (off, auto, on)", config.lazy_mode);
        return std::nullopt;
    }
    GENIEX_LOG_INFO("[Optimise] model params: n_gpu_layers={}, load_mode={}, lazy_mode={}, use_extra_bufts={}",
        mpar.n_gpu_layers,
        llama_load_mode_name(mpar.load_mode),
        static_cast<int>(mpar.lazy_mode),
        mpar.use_extra_bufts);
    return mpar;
}

std::optional<common_params_speculative> build_speculative_params(const geniex_ModelConfig& config) {
    if (!config.spec_type || config.spec_type[0] == '\0' || strcmp(config.spec_type, "none") == 0) {
        return std::nullopt;
    }

    std::vector<common_speculative_type> types =
        common_speculative_types_from_names(string_split<std::string>(config.spec_type, ','));
    types.erase(std::remove(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_NONE), types.end());
    if (types.empty()) {
        GENIEX_LOG_ERROR("unrecognized --spec-type: '{}'", config.spec_type);
        return std::nullopt;
    }

    common_params_speculative spar;
    spar.types       = types;
    spar.draft.n_max = config.spec_n_max > 0 ? config.spec_n_max : 3;
    if (config.spec_n_min > 0) spar.draft.n_min = config.spec_n_min;
    if (config.spec_p_min > 0) spar.draft.p_min = config.spec_p_min;
    return spar;
}

llama_context_params build_context_params(const geniex_ModelConfig& config, int32_t n_ctx_default, Device device,
    const common_params_speculative* spec, OutputReservation output_reservation) {
    // NPU starts at 1024 everywhere. ggml-hexagon's per-ubatch buffers can fail to fastrpc_mmap at that size
    // (model- and device-dependent, e.g. Gemma4-E4B on IQ9), and warmup_with_ubatch_fallback() halves it
    // until they map. See qcom-ai-hub/geniex#1683.
    static const uint32_t ubatch_matrix[3][3] = {
        {2048, 512, 1024},  // Linux
        {2048, 512, 1024},  // Windows
        {1024, 512, 1024}   // Android
    };
    static const bool fa_matrix[3][3] = {
        {true, false, true},  // Linux
        {true, false, true},  // Windows
        {true, false, true}   // Android
    };

    // Decode thread cap (0 = none). On Windows NPU the HTP does the decode work and every extra CPU
    // thread spin-polls each token for no throughput gain. Prefill (n_threads_batch) stays uncapped.
    static const int decode_threads_matrix[3][3] = {
        {0, 0, 0},  // Linux
        {0, 0, 4},  // Windows
        {0, 0, 0}   // Android
    };

    uint32_t ubatch         = ubatch_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];
    bool     fa             = fa_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];
    int      decode_threads = decode_threads_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];

    llama_context_params cpar = llama_context_default_params();
    cpar.swa_full             = false;
    cpar.n_ctx                = config.n_ctx > 0 ? config.n_ctx : n_ctx_default;
    cpar.n_batch              = config.n_batch > 0 ? config.n_batch : 2048;
    cpar.n_ubatch             = config.n_ubatch > 0 ? config.n_ubatch : ubatch;
    cpar.n_seq_max            = config.n_seq_max > 0 ? config.n_seq_max : 1;
    cpar.n_threads            = resolve_n_threads(config.n_threads, device, decode_threads);
    cpar.n_threads_batch      = resolve_n_threads(config.n_threads_batch, device);
    cpar.flash_attn_type      = static_cast<llama_flash_attn_type>(fa);
    cpar.no_perf              = false;

    if (spec) {
        cpar.n_rs_seq     = spec->need_n_rs_seq();
        const auto limits = common_speculative_get_output_limits(
            static_cast<int32_t>(cpar.n_batch), static_cast<int32_t>(cpar.n_seq_max), common_speculative_n_max(spec));
        cpar.n_outputs_max         = std::max<int32_t>(1, limits.total);
        cpar.n_outputs_max_per_seq = std::max<int32_t>(1, limits.per_seq);
    } else if (output_reservation == OutputReservation::LastPerSequence) {
        // Reserve one row per sequence instead of one row per ubatch token.
        cpar.n_outputs_max         = std::max<uint32_t>(1, cpar.n_seq_max);
        cpar.n_outputs_max_per_seq = 1;
    }

    GENIEX_LOG_INFO(
        "[Optimise] context params: n_ctx={}, n_batch={}, n_ubatch={}, n_seq_max={}, n_threads={}, "
        "n_threads_batch={}, flash_attn_type={}, swa_full={}, kv_unified={}, no_perf={}, n_rs_seq={}, "
        "n_outputs_max={}, n_outputs_max_per_seq={}",
        cpar.n_ctx,
        cpar.n_batch,
        cpar.n_ubatch,
        cpar.n_seq_max,
        cpar.n_threads,
        cpar.n_threads_batch,
        static_cast<int>(cpar.flash_attn_type),
        cpar.swa_full,
        cpar.kv_unified,
        cpar.no_perf,
        cpar.n_rs_seq,
        cpar.n_outputs_max,
        cpar.n_outputs_max_per_seq);
    return cpar;
}

void warmup_context(const llama_model* model, llama_context* ctx, uint32_t n_tokens_min) {
    if (llama_model_has_encoder(model) || !llama_model_has_decoder(model)) return;

    const llama_vocab*       vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens;
    if (llama_vocab_bos(vocab) != LLAMA_TOKEN_NULL) tokens.push_back(llama_vocab_bos(vocab));
    if (llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL) tokens.push_back(llama_vocab_eos(vocab));
    if (tokens.empty()) tokens.push_back(0);
    if (tokens.size() < n_tokens_min) tokens.resize(n_tokens_min, tokens.back());

    // llama_decode asserts n_tokens <= n_batch, so clamp like common_init_from_params does.
    const auto n_tokens = std::min<size_t>({tokens.size(), llama_n_batch(ctx), llama_n_ctx(ctx)});
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), static_cast<int32_t>(n_tokens))) != 0) {
        GENIEX_LOG_WARN("model warmup decode failed");
    }
    llama_synchronize(ctx);
    llama_memory_clear(llama_get_memory(ctx), /*clear data=*/true);
    llama_perf_context_reset(ctx);
}

ggml_threadpool_params build_threadpool_params(int n_threads, Device device) {
    // Linux / NPU stays unpinned: strict-pinning 6 threads to cores 2-7 halves
    // HTP decode throughput on Snapdragon X2 Elite (10.6 vs 20.1 tok/s), and
    // llama.cpp's own Snapdragon Linux runs never pin.
    static const bool pin_matrix[3][3] = {
        {false, true, false},   // Linux
        {false, false, false},  // Windows
        {true, true, true}      // Android
    };
    static const uint32_t poll_matrix[3][3] = {
        {0, 1000, 1000},    // Linux
        {0, 0, 0},          // Windows
        {1000, 1000, 1000}  // Android
    };

    uint32_t poll = poll_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];
    bool     pin  = pin_matrix[static_cast<int>(kHostPlatform)][static_cast<int>(device)];

    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);

    if (pin) {
        // Reserve up to 2 cores only if n_threads leaves that slack, to avoid pinning past
        // the real core count or oversubscribing it now that n_threads can reach hardware_concurrency().
        int hw_threads     = static_cast<int>(std::thread::hardware_concurrency());
        int reserved_cores = hw_threads > 0 ? std::max(0, std::min(2, hw_threads - n_threads)) : 2;
        for (int i = 0; i < n_threads; ++i) {
            tpp.cpumask[reserved_cores + i] = true;
        }
        tpp.strict_cpu = true;
    }

    if (poll > 0) {
        tpp.poll = poll;
    }

    return tpp;
}

common_params_sampling build_sampling_params(const geniex_SamplerConfig* cfg) {
    common_params_sampling s;
    if (!cfg) return s;  // null cfg -> upstream defaults

    auto pick = [cfg](uint32_t field, auto value, auto fallback) {
        return (value != 0 || (cfg->set_fields & field) != 0) ? value : fallback;
    };
    s.seed            = pick(GENIEX_SAMPLER_FIELD_SEED, static_cast<uint32_t>(cfg->seed), LLAMA_DEFAULT_SEED);
    s.top_k           = pick(GENIEX_SAMPLER_FIELD_TOP_K, cfg->top_k, 40);
    s.top_p           = pick(GENIEX_SAMPLER_FIELD_TOP_P, cfg->top_p, 0.95f);
    s.min_p           = pick(GENIEX_SAMPLER_FIELD_MIN_P, cfg->min_p, 0.05f);
    s.temp            = pick(GENIEX_SAMPLER_FIELD_TEMPERATURE, cfg->temperature, 0.8f);
    s.penalty_repeat  = pick(GENIEX_SAMPLER_FIELD_REPETITION_PENALTY, cfg->repetition_penalty, 1.0f);
    s.penalty_present = pick(GENIEX_SAMPLER_FIELD_PRESENCE_PENALTY, cfg->presence_penalty, 0.0f);
    s.penalty_freq    = pick(GENIEX_SAMPLER_FIELD_FREQUENCY_PENALTY, cfg->frequency_penalty, 0.0f);

    // Grammar: prefer an inline string, otherwise read it from the grammar file.
    if (cfg->grammar_string && strlen(cfg->grammar_string) > 0) {
        s.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, cfg->grammar_string);
        GENIEX_LOG_DEBUG("Applied grammar string: {}", cfg->grammar_string);
    } else if (cfg->grammar_path && strlen(cfg->grammar_path) > 0) {
        std::ifstream file(cfg->grammar_path);
        if (file.is_open()) {
            std::stringstream buffer;
            buffer << file.rdbuf();
            s.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, buffer.str());
            GENIEX_LOG_DEBUG("Applied grammar from file: {}", cfg->grammar_path);
        } else {
            GENIEX_LOG_ERROR("Failed to read grammar file: {}", cfg->grammar_path);
        }
    }

    const auto& chat_grammar = cfg->chat_template_grammar;
    if (chat_grammar.grammar_type != GENIEX_GRAMMAR_TYPE_NONE) {
        if (!s.grammar.empty()) {
            throw std::invalid_argument("Cannot specify grammar with tools");
        }
        if (chat_grammar.grammar_type != GENIEX_GRAMMAR_TYPE_TOOL_CALLS || !chat_grammar.grammar ||
            chat_grammar.grammar[0] == '\0') {
            throw std::invalid_argument("invalid chat-template grammar");
        }
        if (chat_grammar.trigger_count < 0 || chat_grammar.preserved_token_count < 0 ||
            (chat_grammar.trigger_count > 0 && !chat_grammar.triggers) ||
            (chat_grammar.preserved_token_count > 0 && !chat_grammar.preserved_tokens)) {
            throw std::invalid_argument("invalid chat-template grammar metadata");
        }

        s.grammar      = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, chat_grammar.grammar};
        s.grammar_lazy = chat_grammar.lazy;
        if (chat_grammar.generation_prompt) {
            s.generation_prompt = chat_grammar.generation_prompt;
        }
        for (int32_t i = 0; i < chat_grammar.trigger_count; ++i) {
            const auto&            source = chat_grammar.triggers[i];
            common_grammar_trigger trigger;
            switch (source.trigger_type) {
                case GENIEX_GRAMMAR_TRIGGER_TYPE_TOKEN:
                    trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                    break;
                case GENIEX_GRAMMAR_TRIGGER_TYPE_WORD:
                    trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
                    break;
                case GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN:
                    trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN;
                    break;
                case GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                    trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL;
                    break;
                default:
                    throw std::invalid_argument("invalid chat-template grammar trigger type");
            }
            if (source.value) {
                trigger.value = source.value;
            }
            trigger.token = source.token;
            s.grammar_triggers.push_back(std::move(trigger));
        }
        for (int32_t i = 0; i < chat_grammar.preserved_token_count; ++i) {
            s.preserved_tokens.insert(chat_grammar.preserved_tokens[i]);
        }
    }

    return s;
}

void free_chat_template_grammar(geniex_ChatTemplateGrammar* grammar) {
    if (!grammar) {
        return;
    }
    free(grammar->grammar);
    free(grammar->generation_prompt);
    for (int32_t i = 0; i < grammar->trigger_count; ++i) {
        free(grammar->triggers[i].value);
    }
    free(grammar->triggers);
    free(grammar->preserved_tokens);
    *grammar = {};
}

bool copy_chat_template_grammar(const common_params_sampling& sampling, geniex_ChatTemplateGrammar* output) {
    if (!output) {
        return false;
    }
    *output = {};
    if (sampling.grammar.type != COMMON_GRAMMAR_TYPE_TOOL_CALLS || sampling.grammar.empty()) {
        return true;
    }

    output->grammar_type      = GENIEX_GRAMMAR_TYPE_TOOL_CALLS;
    output->grammar           = strdup(common_grammar_value(sampling.grammar).c_str());
    output->lazy              = sampling.grammar_lazy;
    output->generation_prompt = strdup(sampling.generation_prompt.c_str());
    if (!output->grammar || !output->generation_prompt) {
        free_chat_template_grammar(output);
        return false;
    }

    if (!sampling.grammar_triggers.empty()) {
        output->triggers = static_cast<geniex_GrammarTrigger*>(
            calloc(sampling.grammar_triggers.size(), sizeof(geniex_GrammarTrigger)));
        if (!output->triggers) {
            free_chat_template_grammar(output);
            return false;
        }
        output->trigger_count = static_cast<int32_t>(sampling.grammar_triggers.size());
        for (int32_t i = 0; i < output->trigger_count; ++i) {
            const auto& source = sampling.grammar_triggers[i];
            auto&       target = output->triggers[i];
            switch (source.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                    target.trigger_type = GENIEX_GRAMMAR_TRIGGER_TYPE_TOKEN;
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                    target.trigger_type = GENIEX_GRAMMAR_TRIGGER_TYPE_WORD;
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                    target.trigger_type = GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN;
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                    target.trigger_type = GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL;
                    break;
                default:
                    free_chat_template_grammar(output);
                    return false;
            }
            target.value = strdup(source.value.c_str());
            target.token = source.token;
            if (!target.value) {
                free_chat_template_grammar(output);
                return false;
            }
        }
    }

    if (!sampling.preserved_tokens.empty()) {
        output->preserved_tokens = static_cast<int32_t*>(calloc(sampling.preserved_tokens.size(), sizeof(int32_t)));
        if (!output->preserved_tokens) {
            free_chat_template_grammar(output);
            return false;
        }
        output->preserved_token_count = static_cast<int32_t>(sampling.preserved_tokens.size());
        int32_t i                     = 0;
        for (const llama_token token : sampling.preserved_tokens) {
            output->preserved_tokens[i++] = token;
        }
    }

    return true;
}

std::optional<std::vector<ggml_backend_dev_t>> resolve_devices(const char* device_id) {
    std::vector<ggml_backend_dev_t> devices;
    if (!device_id || device_id[0] == '\0') {
        return devices;  // empty: caller uses the model default
    }

    const std::string device_str(device_id);
    bool              any_name = false;
    size_t            start    = 0;
    while (start <= device_str.size()) {
        size_t            end  = device_str.find(',', start);
        const std::string name = device_str.substr(start, end == std::string::npos ? end : end - start);
        start                  = (end == std::string::npos) ? device_str.size() + 1 : end + 1;
        if (name.empty()) {
            continue;
        }
        any_name = true;

        auto* dev = ggml_backend_dev_by_name(name.c_str());
        if (!dev) {
            GENIEX_LOG_WARN("Device '{}' not found, skipping", name);
            continue;
        }
        devices.push_back(dev);
        GENIEX_LOG_INFO("Found device: {}", name);
    }

    if (any_name && devices.empty()) {
        GENIEX_LOG_ERROR("No valid devices found in '{}'", device_id);
        return std::nullopt;
    }
    if (!devices.empty()) {
        GENIEX_LOG_INFO("Using {} device(s): {}", devices.size(), device_id);
        devices.push_back(nullptr);  // NULL terminator for llama_model_params::devices
    }
    return devices;
}

// IQ9: HTP0 row-splits across both NSPs (small models, mmproj), HTP1-HTP3 are single sessions on NSP0 and HTP4-HTP6
// on NSP1 (the >= 6 GiB splits), HTP7-HTP9 row-split across both NSPs like HTP0 (the 2-6 GiB split). An NSP opens
// at most four sessions, and only the devices a load uses open one.
constexpr const char* kIq9HexagonDevices =
    "HTP0[0-1:0],HTP1[0:1],HTP2[0:2],HTP3[0:3],HTP4[1:1],HTP5[1:2],HTP6[1:3],HTP7[0-1:4],HTP8[0-1:5],HTP9[0-1:6]";
// Nord (SA8797P): four NSPs, two devices that each row-split across all of them; the second is spare for the mmproj.
constexpr const char* kNordHexagonDevices = "HTP0[0-3:0],HTP1[0-3:1]";
constexpr const char* kIq9DualNspSplit    = "HTP7,HTP8,HTP9";
// IQ8: one NSP, opened as four sessions. HTP1-HTP3 take the layer split, HTP0 the small models and the mmproj.
constexpr const char* kIq8HexagonDevices = "4";
constexpr const char* kIq8Split          = "HTP1,HTP2,HTP3";
constexpr uintmax_t   kIq8SplitBytes     = 3ull << 30;

bool iq9_host() {
    static const bool iq9 = [] {
        char* chipset = nullptr;
        geniex_model_detect_chipset(/*offline=*/1, &chipset);
        const bool match = chipset && std::string_view(chipset) == "qualcomm-qcs9075";
        if (chipset) geniex_free(chipset);
        return match;
    }();
    return iq9;
}

namespace {

bool iq8_host() {
    static const bool iq8 = [] {
        char* chipset = nullptr;
        geniex_model_detect_chipset(/*offline=*/1, &chipset);
        const bool match = chipset && std::string_view(chipset) == "qualcomm-qcs8275";
        if (chipset) geniex_free(chipset);
        return match;
    }();
    return iq8;
}

}  // namespace

bool nord_host() {
    static const bool nord = [] {
        char* chipset = nullptr;
        geniex_model_detect_chipset(/*offline=*/1, &chipset);
        const std::string_view name  = chipset ? chipset : "";
        const bool             match = name == "SA8797P" || name == "QAM8797P";
        if (chipset) geniex_free(chipset);
        return match;
    }();
    return nord;
}

bool sm8650_host() {
    static const bool sm8650 = [] {
        char* chipset = nullptr;
        geniex_model_detect_chipset(/*offline=*/1, &chipset);
        const bool match = chipset && std::string_view(chipset) == "SM8650";
        if (chipset) geniex_free(chipset);
        return match;
    }();
    return sm8650;
}

const char* linux_hexagon_devices() {
    if (!std::filesystem::exists("/dev/fastrpc-cdsp1")) return iq8_host() ? kIq8HexagonDevices : "2";
    return iq9_host() ? kIq9HexagonDevices : "HTP0[0-1:0],HTP1[0-1:1]";
}

const char* android_hexagon_devices() { return nord_host() ? kNordHexagonDevices : "2"; }

bool iq9_hexagon_layout() {
    const char* env = std::getenv("GGML_HEXAGON_DEVICES");
    return env && std::strcmp(env, kIq9HexagonDevices) == 0;
}

namespace {

bool iq8_hexagon_layout() {
    const char* env = std::getenv("GGML_HEXAGON_DEVICES");
    return env && std::strcmp(env, kIq8HexagonDevices) == 0 && iq8_host();
}

// Tensor size from GGUF metadata, 0 if absent.
uint64_t gguf_tensor_bytes(const char* path, const char* name) {
    gguf_init_params params{/*no_alloc=*/true, /*ctx=*/nullptr};
    gguf_context*    ctx = gguf_init_from_file(path, params);
    if (!ctx) return 0;
    const int64_t  id    = gguf_find_tensor(ctx, name);
    const uint64_t bytes = id >= 0 ? gguf_get_tensor_size(ctx, id) : 0;
    gguf_free(ctx);
    return bytes;
}

}  // namespace

bool per_layer_embd_no_host(const char* model_path) {
    if (!model_path) return false;
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(model_path, ec);
    if (!sm8650_host() && (ec || size < (4ull << 30))) return false;
    return gguf_tensor_bytes(model_path, "per_layer_token_embd.weight") > 0;
}

NpuLayerSplit select_npu_layer_split(std::vector<ggml_backend_dev_t>& selection, const char* model_path) {
    NpuLayerSplit layout;
    const bool    iq9 = iq9_hexagon_layout();
    if (!(iq9 || iq8_hexagon_layout()) || !model_path) return layout;
    // resolve_devices() output is null-terminated: plain `npu` is {HTP0, nullptr}.
    if (selection.size() != 2 || !selection[0] || std::strcmp(ggml_backend_dev_name(selection[0]), "HTP0") != 0) {
        return layout;
    }

    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(model_path, ec);
    if (ec || size < (iq9 ? (2ull << 30) : kIq8SplitBytes)) return layout;
    // Up to 6 GiB (4B-9B Q4) a three-way split over HTP7-HTP9 runs every layer on both NSPs at once and leaves HTP0
    // to the mmproj. Past that its sessions run out of IOVA (Qwen3.5-9B Q6_K: fastrpc_mmap fails, the device can
    // reboot), so 6-8 GiB take two single-NSP sessions per NSP and larger models (e.g. Qwen3-30B-A3B) all seven.
    // Those keep the per-NSP grouping: alternating cdsp/cdsp1 between consecutive layers aborts with dsp-rsp
    // INTERNAL-ERROR.
    const bool  all     = iq9 && size >= (8ull << 30);
    const char* devices = !iq9                   ? kIq8Split
                          : all                  ? "HTP0,HTP1,HTP2,HTP3,HTP4,HTP5,HTP6"
                          : size >= (6ull << 30) ? "HTP1,HTP2,HTP4,HTP5"
                                                 : kIq9DualNspSplit;
    auto        split   = resolve_devices(devices);
    if (!split || split->empty()) return layout;
    const char* board = iq9 ? "IQ9" : "IQ8";
    GENIEX_LOG_INFO("{} NPU: {} MiB model, layer-splitting across {}", board, size >> 20, devices);
    selection = std::move(*split);

    // On the seven-way split the last session also holds the output layer, whose ubatch x vocab logits buffer
    // (~450 MiB at 768 for Qwen3) no longer maps next to a full share of layers under GGML_HEXAGON_MBUF 64,64:
    // give it 0.3 of a share. See qcom-ai-hub/geniex#1863. On IQ8 the output weight alone can be ~850 MiB
    // (Qwen3.5-9B): next to a full share HTP3 fails to map, at 0.6 the three sessions come out even.
    if (all || !iq9) {
        const size_t n_split = selection.size() - 1;  // drop the null terminator
        layout.tensor_split.assign(llama_max_devices(), 0.0f);
        std::fill_n(layout.tensor_split.begin(), n_split, 1.0f);
        layout.tensor_split[n_split - 1] = all ? 0.3f : 0.6f;
    }
    // CPU-kept tensors go in the first session's host buffer; Gemma4-E2B/E4B per-layer embeddings (1.5-2.2 GiB)
    // don't fit there. Only those skip it: no_host hangs Qwen3.5-4B's 4K warmup.
    const uint64_t per_layer_embd = gguf_tensor_bytes(model_path, "per_layer_token_embd.weight");
    if (per_layer_embd > 0) {
        GENIEX_LOG_INFO("{} NPU: {} MiB of per-layer embeddings stay on the CPU, not in an HTP host buffer",
            board,
            per_layer_embd >> 20);
        layout.no_host = true;
    }
    return layout;
}

bool warmup_with_ubatch_fallback(llama_model* model, llama_context*& ctx, llama_context_params& cpar,
    const geniex_ModelConfig& config, Device device, const Threadpools& pools) {
    constexpr uint32_t kMinUbatch = 128;
    const bool         ladder     = device == Device::NPU && config.n_ubatch <= 0;
    for (;;) {
        try {
            // A two-token warmup can pass while a full ubatch still fails to map (Gemma4-E4B on IQ9 at 512), so the
            // retry only helps if the warmup decodes as many tokens as a prefill chunk.
            warmup_context(model, ctx, ladder ? cpar.n_ubatch : 0);
            return true;
        } catch (const std::exception& e) {
            if (!ladder || cpar.n_ubatch <= kMinUbatch) throw;
            const uint32_t failed = cpar.n_ubatch;
            cpar.n_ubatch         = std::max(kMinUbatch, cpar.n_ubatch / 2);
            GENIEX_LOG_WARN("NPU: warmup at n_ubatch {} failed ({}); retrying at {}", failed, e.what(), cpar.n_ubatch);
        }
        llama_free(ctx);
        ctx = llama_init_from_model(model, cpar);
        if (!ctx) return false;
        pools.reattach(ctx);
    }
}

void apply_device_selection(llama_model_params& mpar, std::vector<ggml_backend_dev_t>& selection, Device device) {
    static ggml_backend_dev_t no_devices[] = {nullptr};
    if (selection.empty()) {
        if (device == Device::CPU) {
            mpar.devices = no_devices;
            return;
        }
        // Mirror llama.cpp's default pick (llama.cpp: "default device selection"): non-RPC GPU devices, plus iGPUs only
        // when there is no GPU, but keep just the first HTP.
        bool                            seen_htp    = false;
        bool                            skipped_htp = false;
        std::vector<ggml_backend_dev_t> gpus;
        std::vector<ggml_backend_dev_t> igpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev  = ggml_backend_dev_get(i);
            const auto         type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            if (std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) == "RPC") continue;
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU && std::strncmp(ggml_backend_dev_name(dev), "HTP", 3) == 0) {
                if (seen_htp) {
                    skipped_htp = true;
                    continue;
                }
                seen_htp = true;
            }
            (type == GGML_BACKEND_DEVICE_TYPE_GPU ? gpus : igpus).push_back(dev);
        }
        std::vector<ggml_backend_dev_t> defaults = gpus.empty() ? igpus : gpus;
        if (!skipped_htp) return;  // at most one HTP: llama.cpp's own default is already what we want.
        GENIEX_LOG_INFO("Default device list restricted to {} device(s); spare HTP sessions are left to the mmproj",
            defaults.size());
        selection = std::move(defaults);
        selection.push_back(nullptr);
    }
    mpar.devices = selection.data();
}

ggml_backend_dev_t resolve_vision_device(const std::vector<ggml_backend_dev_t>& lm_devices) {
    if (lm_devices.empty()) return nullptr;

    auto is_htp = [](ggml_backend_dev_t dev) {
        const char* name = dev ? ggml_backend_dev_name(dev) : nullptr;
        return name && std::strncmp(name, "HTP", 3) == 0;
    };

    if (!is_htp(lm_devices.front())) {
        return lm_devices.front();  // GPU/CPU: no session-contention concern, keep as-is.
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!is_htp(dev)) continue;
        // Next to the seven-way split, an HTP7-HTP9 session would be a fifth on each NSP (error 0x73).
        if (iq9_hexagon_layout() &&
            std::string_view(kIq9DualNspSplit).find(ggml_backend_dev_name(dev)) != std::string_view::npos)
            continue;
        bool used_by_lm =
            std::any_of(lm_devices.begin(), lm_devices.end(), [&](ggml_backend_dev_t d) { return d == dev; });
        if (!used_by_lm) {
            GENIEX_LOG_INFO("Using separate HTP session '{}' for mmproj", ggml_backend_dev_name(dev));
            return dev;
        }
    }

    GENIEX_LOG_WARN(
        "No spare HTP session for mmproj; sharing '{}' with the LM, which may fail to allocate its compute buffer. "
        "Raise GGML_HEXAGON_DEVICES by one to give it its own",
        ggml_backend_dev_name(lm_devices.front()));
    return lm_devices.front();
}

void apply_tool_fields(common_chat_msg& msg, const geniex_ToolCall* tool_calls, int32_t tool_call_count,
    const char* tool_call_id, const char* tool_name) {
    if (tool_calls && tool_call_count > 0) {
        msg.tool_calls.reserve(static_cast<size_t>(tool_call_count));
        for (int32_t i = 0; i < tool_call_count; ++i) {
            const geniex_ToolCall& src = tool_calls[i];
            if (!src.name) {
                GENIEX_LOG_WARN("Skipping tool call {} with null name", i);
                continue;
            }
            common_chat_tool_call tc;
            tc.name      = src.name;
            tc.arguments = src.arguments ? src.arguments : "{}";
            tc.id        = src.id ? src.id : "";
            msg.tool_calls.push_back(std::move(tc));
        }
    }
    if (tool_call_id) msg.tool_call_id = tool_call_id;
    if (tool_name) msg.tool_name = tool_name;
}

}  // namespace geniex
