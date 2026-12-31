// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "plugin/Plugin.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(_WIN32)
#include <windows.h>

#include <vector>
#endif

#include "asr.h"
#include "build-info.h"
#include "build_config.h"
#include "common.h"
#include "ggml-backend.h"
#include "htp_session.h"
#include "llama.h"
#include "llm.h"
#include "logging.h"
#include "mtmd-helper.h"
#include "params.h"
#include "vlm.h"
#include "whisper.h"

namespace {

void set_hexagon_option(const char* name, int32_t value, int32_t default_value = -1) {
    if (value < 0) {
        if (std::getenv(name)) return;
        value = default_value;
    }
    if (value < 0) return;
    const char text[] = {static_cast<char>('0' + value), '\0'};
#if defined(_WIN32)
    if (_putenv_s(name, text) != 0) throw std::runtime_error(std::string("failed to set ") + name);
#else
    if (setenv(name, text, 1) != 0) throw std::runtime_error(std::string("failed to set ") + name);
#endif
}

void apply_hexagon_config() {
    geniex_LlamaCppHexagonConfig config{-1, -1, -1};
    if (geniex_get_llama_cpp_hexagon_config(&config) != GENIEX_SUCCESS) {
        throw std::runtime_error("failed to read llama.cpp Hexagon configuration");
    }
    // Matmul defaults to W8A8 INT HMX (as upstream does); pass mm_select=2 or GGML_HEXAGON_MM_SELECT=2 for FP16 HMX.
    // FWHT is pinned off (upstream's current default) so W8A8 stays plain 2K-group INT HMX. Flash attention stays
    // with upstream's default, including its FP16 fallback on v73 multi-session setups (IQ9), which an explicit
    // FA_SELECT here would bypass.
    set_hexagon_option("GGML_HEXAGON_MM_SELECT", config.mm_select, 3);
    set_hexagon_option("GGML_HEXAGON_MM_FWHT", config.mm_fwht, 0);
    set_hexagon_option("GGML_HEXAGON_FA_SELECT", config.fa_select);
}

void ggml_to_geniex_log(ggml_log_level l, const char* t, void*) {
    geniex_LogLevel level;
    switch (l) {
        case GGML_LOG_LEVEL_DEBUG:
            level = GENIEX_LOG_LEVEL_TRACE;
            break;
        case GGML_LOG_LEVEL_INFO:
            level = GENIEX_LOG_LEVEL_DEBUG;
            break;
        case GGML_LOG_LEVEL_WARN:
            level = GENIEX_LOG_LEVEL_INFO;
            break;
        case GGML_LOG_LEVEL_ERROR:
            level = GENIEX_LOG_LEVEL_WARN;
            break;
        case GGML_LOG_LEVEL_CONT:  // drop CONT level
        default:
            return;
    }
    std::string_view s = t ? t : "";
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    if (s.empty()) return;
    GENIEX_LEVEL_LOG(level, "{}", s);
}

}  // namespace

namespace geniex {

class LlamaPlugin : public Plugin {
   public:
    LlamaPlugin() {
        GENIEX_LOG_TRACE("creating and initializing llama plugin");
        apply_hexagon_config();
        llama_log_set(ggml_to_geniex_log, nullptr);
        mtmd_helper_log_set(ggml_to_geniex_log, nullptr);
        whisper_log_set(ggml_to_geniex_log, nullptr);

        // Expose a spare HTP device (HTP1) so the mmproj can run apart from the LM's HTP0
        // (see params.cpp resolve_vision_device); sharing HTP0 aborts on E4B / Qwen3-ASR input.
        // On dual-NPU targets each device row-splits across both NPUs, one virtual session
        // apiece. IQ9 also exposes single sessions so >= 2 GiB models can layer-split across them
        // (see params.cpp linux_hexagon_devices). Read once at backend registration below.
        // Callers can override.
        if (!std::getenv("GGML_HEXAGON_DEVICES") && !std::getenv("GGML_HEXAGON_NDEV")) {
#if defined(_WIN32)
            _putenv_s("GGML_HEXAGON_DEVICES", "2");
#elif defined(__linux__) && !defined(__ANDROID__)
            setenv("GGML_HEXAGON_DEVICES", geniex::linux_hexagon_devices(), 0);
#else
            setenv("GGML_HEXAGON_DEVICES", geniex::android_hexagon_devices(), 0);
#endif
        }

        if (!std::getenv("GGML_HEXAGON_MBUF")) {
#if !defined(__ANDROID__) && defined(__linux__)
            // ggml-hexagon's default 1 GiB host-buffer mmap cap can exceed what the fastrpc/CMA pool
            // can satisfy as one contiguous chunk on some HTP targets (e.g. IQ9), failing to map a
            // model's own weight buffer even with session contention already solved. Cap it lower so
            // large weight tensors get chunked, unless the caller already set an override.
            // Format is <dyn>,<static>,<total> (llama.cpp 9c2e0e491); a single value only caps the
            // dynamic (compute) buffers and leaves weights/KV at 1 GiB, so set both.
            // See qcom-ai-hub/geniex#1683.
            // IQ9 takes 128 MiB compute chunks: with 64 the compute buffer of Qwen3.5-4B on both NPUs at n_ubatch
            // 1024 grows from 158 to 204 MiB and no longer fits next to the weights.
            setenv("GGML_HEXAGON_MBUF", geniex::iq9_host() ? "128,64" : "64,64", 1);
#endif
        }

        std::filesystem::path backend_dir;
#if defined(_WIN32)
        // On Windows, use wide string API to properly handle Unicode paths
        size_t required_size = 0;
        _wgetenv_s(&required_size, nullptr, 0, L"GENIEX_PLUGIN_PATH");
        if (required_size > 0) {
            std::vector<wchar_t> env_buffer(required_size);
            _wgetenv_s(&required_size, env_buffer.data(), required_size, L"GENIEX_PLUGIN_PATH");
            if (env_buffer[0] != L'\0') {
                backend_dir = std::filesystem::path(env_buffer.data());
            }
        }
#else   // _WIN32
        auto env_plugin_path = std::getenv("GENIEX_PLUGIN_PATH");
        if (env_plugin_path) {
            backend_dir = std::filesystem::path(env_plugin_path);
        }
#endif  // _WIN32

        if (!backend_dir.empty()) {
            const auto nested_backend_dir = backend_dir / "llama_cpp";
            if (std::filesystem::is_directory(nested_backend_dir)) {
                backend_dir = nested_backend_dir;
            }
        }

        GENIEX_LOG_DEBUG("Setting ADSP_LIBRARY_PATH to {}", backend_dir.u8string());
#if defined(_WIN32)
        _putenv_s("ADSP_LIBRARY_PATH", backend_dir.u8string().c_str());
#else
        setenv("ADSP_LIBRARY_PATH", backend_dir.u8string().c_str(), 1);
#endif

        if (!backend_dir.empty()) {
#if defined(_WIN32)
            // LoadLibrary() does not reliably resolve transitive DLL dependencies
            // from the DLL's own directory in this Bazel runfiles layout.
            if (!SetDllDirectoryW(backend_dir.wstring().c_str())) {
                GENIEX_LOG_WARN("Failed to set DLL search directory to {}", backend_dir.u8string());
            }
#endif  // _WIN32
#if defined(GGML_BACKEND_DL)
            // Without DL, backends arrive via DT_NEEDED and self-register from GGML_USE_*.
            auto path = backend_dir.u8string();
            GENIEX_LOG_DEBUG("Loading GGML backend from path: {}", path);
            ggml_backend_load_all_from_path(path.c_str());
#endif  // GGML_BACKEND_DL
        }

        llama_backend_init();
    }

    ~LlamaPlugin() override { GENIEX_LOG_TRACE("destroying llama plugin"); }

    const char* version() override { return llama_commit(); }

    int32_t get_device_list(const geniex_GetDeviceListInput* input, geniex_GetDeviceListOutput* output) override {
        GENIEX_LOG_TRACE("getting device list");
        if (!input || !output) {
            return GENIEX_ERROR_COMMON_INVALID_INPUT;
        }

        auto count = ggml_backend_dev_count();
        auto ids   = (const char**)malloc(count * sizeof(const char*));
        auto names = (const char**)malloc(count * sizeof(const char*));
        if (!ids || !names) {
            return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
        }

        for (size_t i = 0; i < count; ++i) {
            auto* dev = ggml_backend_dev_get(i);
            ids[i]    = ggml_backend_dev_name(dev);
            names[i]  = ggml_backend_dev_description(dev);
        }
        GENIEX_LOG_TRACE("device count: {}", count);
        output->device_ids   = ids;
        output->device_names = names;
        output->device_count = static_cast<int32_t>(count);
        return GENIEX_SUCCESS;
    }

    ILlm* create_llm() override { return new geniex::LlamaLlm; }

    IVlm* create_vlm() override { return new geniex::LlamaVlm; }

    IAsr* create_asr() override { return new geniex::LlamaAsr; }

    void on_foreign_plugin_load() override { htp::release_sessions_if_idle(); }
};

}  // namespace geniex

#ifdef GENIEX_STATIC

#else

geniex_PluginId plugin_id() { return geniex::build_config::kPluginIdLlamaCpp; }

geniex::Plugin* create_plugin() {
    try {
        GENIEX_LOG_TRACE("creating llama plugin");
        return new geniex::LlamaPlugin;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to create llama plugin: {}", e.what());
        return nullptr;
    }
}

#endif
