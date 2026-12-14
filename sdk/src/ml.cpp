// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include <stdlib.h>

#include "geniex.h"

#if defined(_WIN32)
#define portable_strdup _strdup
#else
#define portable_strdup strdup
#endif

#include <cstdlib>
#include <iostream>
#include <string>

#include "build_config.h"
#include "logging.h"
#include "registry.h"
#include "utils.h"

#ifdef _WIN32
#include <windows.h>
#endif

// Baseline armv8.0 boards (e.g. unoq) lack the armv8.2 features this build bakes
// in, so bail cleanly instead of SIGILL. Keep in sync with -march; the CPU-only
// build has nothing to check. See #1217.
#if defined(__linux__) && defined(__aarch64__) && !defined(GENIEX_CPU_ONLY)
#include <asm/hwcap.h>
#include <sys/auxv.h>

static bool cpu_features_supported() {
    unsigned long need = HWCAP_ATOMICS | HWCAP_ASIMDRDM | HWCAP_ASIMDDP | HWCAP_FPHP | HWCAP_ASIMDHP | HWCAP_CRC32;
    return (getauxval(AT_HWCAP) & need) == need;
}
#else
static bool cpu_features_supported() { return true; }
#endif

using namespace geniex;

// Default log handler — always compiled. Emits to stderr with optional ANSI
// coloring (disabled when NO_COLOR is set). Filtering is the embedder's job.
static void default_log_handler(geniex_LogLevel level, const char* msg) {
    const char* prefix;
    const char* colorCode;
    switch (level) {
        case GENIEX_LOG_LEVEL_TRACE:
            prefix    = "[TRACE] ";
            colorCode = "\033[90m";
            break;
        case GENIEX_LOG_LEVEL_DEBUG:
            prefix    = "[DEBUG] ";
            colorCode = "\033[34m";
            break;
        case GENIEX_LOG_LEVEL_INFO:
            prefix    = "[ INFO] ";
            colorCode = "\033[32m";
            break;
        case GENIEX_LOG_LEVEL_WARN:
            prefix    = "[ WARN] ";
            colorCode = "\033[33m";
            break;
        case GENIEX_LOG_LEVEL_ERROR:
            prefix    = "[ERROR] ";
            colorCode = "\033[31m";
            break;
        default:
            return;
    }
    std::cerr << colorCode << prefix << msg << "\033[0m" << std::endl;
}

static void lock_qairt_runtime_path();

int32_t geniex_init(void) {
#ifdef _WIN32
    // set console output to UTF-8 code page for Windows
    SetConsoleOutputCP(CP_UTF8);
#endif

    GENIEX_LOG_DEBUG("initializing ml");

    // Bail before scan_plugins loads a backend built with armv8.2 instructions
    // this CPU can't run, which would otherwise SIGILL deep in inference.
    if (!cpu_features_supported()) {
        GENIEX_LOG_ERROR(
            "this device's CPU lacks features required by geniex; "
            "running would crash with an illegal instruction");
        return GENIEX_ERROR_COMMON_NOT_SUPPORTED;
    }

    try {
        Registry::instance().scan_plugins();
        lock_qairt_runtime_path();
        return GENIEX_SUCCESS;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to initialize ml: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}

int32_t geniex_register_plugin(geniex_plugin_id_func plugin_id_func, geniex_create_plugin_func create_func) {
    GENIEX_LOG_DEBUG("register plugin");

    try {
        void* plugin_id     = (void*)plugin_id_func;
        void* create_plugin = (void*)create_func;
        Registry::instance().register_plugin(plugin_id, create_plugin);
        return GENIEX_SUCCESS;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to register plugin: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}

int32_t geniex_deinit(void) {
    GENIEX_LOG_DEBUG("deinitializing ml");

    try {
        // Clean up the registry to ensure proper plugin destruction
        geniex::Registry::instance().clear();
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("geniex_deinit() - Error during registry cleanup: {}", e.what());
    }

    return GENIEX_SUCCESS;
}

// Logging

geniex_log_callback geniex_log = default_log_handler;

// Every level is forwarded by default; see geniex_set_log_level.
geniex_LogLevel geniex_log_level = GENIEX_LOG_LEVEL_TRACE;

int32_t geniex_set_log(geniex_log_callback callback) {
    geniex_log = callback;
    return GENIEX_SUCCESS;
}

int32_t geniex_set_log_level(geniex_LogLevel level) {
    if (level < GENIEX_LOG_LEVEL_TRACE || level > GENIEX_LOG_LEVEL_ERROR) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    geniex_log_level = level;
    return GENIEX_SUCCESS;
}

// QAIRT runtime override

static std::string qairt_runtime_path;

// Latched by the first geniex_init and never cleared: QnnHtp is loaded once and the
// plugin never unloads it, so a later path cannot take effect -- not even after a
// geniex_deinit / geniex_init cycle, which leaves the QNN libraries resident.
static bool qairt_runtime_path_locked = false;

static void lock_qairt_runtime_path() { qairt_runtime_path_locked = true; }

int32_t geniex_set_qairt_runtime_path(const char* path) {
    if (qairt_runtime_path_locked) {
        GENIEX_LOG_ERROR(
            "geniex_set_qairt_runtime_path must be called before geniex_init; QnnHtp is already "
            "loaded and stays resident, so run another QAIRT runtime in a fresh process");
        return GENIEX_ERROR_COMMON_ALREADY_INITIALIZED;
    }
    qairt_runtime_path = (path != nullptr) ? path : "";
    return GENIEX_SUCCESS;
}

const char* geniex_get_qairt_runtime_path(void) { return qairt_runtime_path.c_str(); }

static geniex_LlamaCppHexagonConfig llama_cpp_hexagon_config = {-1, -1, -1};

int32_t geniex_set_llama_cpp_hexagon_config(const geniex_LlamaCppHexagonConfig* config) {
    if (!config || config->mm_select < -1 || config->mm_select > 3 || config->mm_fwht < -1 || config->mm_fwht > 1 ||
        config->fa_select < -1 || config->fa_select > 3) {
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }
    llama_cpp_hexagon_config = *config;
    return GENIEX_SUCCESS;
}

int32_t geniex_get_llama_cpp_hexagon_config(geniex_LlamaCppHexagonConfig* config) {
    if (!config) return GENIEX_ERROR_COMMON_INVALID_INPUT;
    *config = llama_cpp_hexagon_config;
    return GENIEX_SUCCESS;
}

static std::string qairt_optrace_path;

int32_t geniex_set_qairt_optrace_path(const char* path) {
    qairt_optrace_path = (path != nullptr) ? path : "";
    return GENIEX_SUCCESS;
}

const char* geniex_get_qairt_optrace_path(void) { return qairt_optrace_path.c_str(); }

void geniex_free(void* ptr) {
    if (ptr) free(ptr);
}

// Version

const char* version = build_config::kBridgeVersion;

const char* geniex_version() { return version; }

const char* geniex_get_plugin_version(geniex_PluginId plugin_id) {
    if (!plugin_id) {
        GENIEX_LOG_ERROR("plugin_id is nullptr");
        return nullptr;
    }
    try {
        auto plugin = Registry::instance().get<Plugin>(plugin_id);
        return plugin ? plugin->version() : nullptr;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to get plugin version for {}: {}", plugin_id, e.what());
        return nullptr;
    }
}

// Get Plugin List

int32_t geniex_get_plugin_list(geniex_GetPluginListOutput* output) {
    GENIEX_LOG_TRACE("getting plugin list: {}", output);
    if (!output) {
        GENIEX_LOG_ERROR("output is nullptr");
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    try {
        auto plugin_list = Registry::instance().get_plugin_list();
        if (plugin_list.empty()) {
            output->plugin_ids   = nullptr;
            output->plugin_count = 0;
            return GENIEX_SUCCESS;
        }

        output->plugin_ids = static_cast<geniex_PluginId*>(calloc(plugin_list.size(), sizeof(geniex_PluginId)));
        if (!output->plugin_ids) {
            GENIEX_LOG_ERROR("failed to allocate memory for plugin IDs");
            return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
        }
        output->plugin_count = static_cast<int32_t>(plugin_list.size());

        for (int32_t i = 0; i < output->plugin_count; i++) {
            output->plugin_ids[i] = portable_strdup(plugin_list[i].c_str());
            if (!output->plugin_ids[i]) {
                GENIEX_LOG_ERROR("failed to duplicate plugin ID at index {}", i);
                for (int32_t j = 0; j < i; j++) {
                    std::free(const_cast<char*>(output->plugin_ids[j]));
                }
                std::free(output->plugin_ids);
                output->plugin_ids   = nullptr;
                output->plugin_count = 0;
                return GENIEX_ERROR_COMMON_MEMORY_ALLOCATION;
            }
        }
        return GENIEX_SUCCESS;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to get plugin list: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}

// Get Device List

int32_t geniex_get_device_list(const geniex_GetDeviceListInput* input, geniex_GetDeviceListOutput* output) {
    GENIEX_LOG_TRACE("getting device list: {}", input);
    if (!input || !input->plugin_id || !output) {
        GENIEX_LOG_ERROR("input or input->plugin_id or output is nullptr");
        return GENIEX_ERROR_COMMON_INVALID_INPUT;
    }

    try {
        auto plugin = Registry::instance().get<Plugin>(input->plugin_id);
        if (plugin) {
            return plugin->get_device_list(input, output);
        } else {
            GENIEX_LOG_ERROR("failed to get device list for plugin: {}", input->plugin_id);
            return GENIEX_ERROR_COMMON_UNKNOWN;
        }
        return GENIEX_SUCCESS;
    } catch (const PluginNotFoundException&) {
        GENIEX_LOG_ERROR("plugin not found: {}", input->plugin_id);
        return GENIEX_ERROR_COMMON_PLUGIN_INVALID;
    } catch (const PluginLoadException&) {
        GENIEX_LOG_ERROR("plugin load error: {}", input->plugin_id);
        return GENIEX_ERROR_COMMON_PLUGIN_LOAD;
    } catch (const std::exception& e) {
        GENIEX_LOG_ERROR("failed to get device list: {}", e.what());
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
}
