// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

/**
 * @file geniex.h
 * @brief Unified C API for machine learning operations
 *
 * This header provides a C interface for language models (LLM) and multimodal
 * models (VLM).
 *
 * All functions return status codes where applicable, with negative values indicating errors.
 * Memory management follows RAII principles - use corresponding destroy/free functions.
 */

#include <stdbool.h>
#include <stdint.h>

#ifdef GENIEX_SHARED
#if defined(_WIN32) && !defined(__MINGW32__)
#ifdef GENIEX_BUILD
#define GENIEX_API __declspec(dllexport)
#else
#define GENIEX_API __declspec(dllimport)
#endif
#else
#define GENIEX_API __attribute__((visibility("default")))
#endif
#else
#define GENIEX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Error code enumeration for ML operations */
typedef enum {
    /** ===== SUCCESS ===== */

    GENIEX_SUCCESS = 0, /**< Operation completed successfully */

    /* ===== COMMON ERRORS (100xxx) ===== */

    GENIEX_ERROR_COMMON_UNKNOWN             = -100000, /**< Unknown error */
    GENIEX_ERROR_COMMON_INVALID_INPUT       = -100001, /**< Invalid input parameters or handle */
    GENIEX_ERROR_COMMON_INVALID_DEVICE      = -100002, /**< Unknown device alias (cpu/gpu/npu/hybrid) */
    GENIEX_ERROR_COMMON_MEMORY_ALLOCATION   = -100003, /**< Memory allocation failed */
    GENIEX_ERROR_COMMON_FILE_NOT_FOUND      = -100004, /**< File not found or inaccessible */
    GENIEX_ERROR_COMMON_NETWORK             = -100005, /**< Network failure (timeout, bad status, DNS, proxy, ...) */
    GENIEX_ERROR_COMMON_CANCELLED           = -100006, /**< Operation cancelled by caller */
    GENIEX_ERROR_COMMON_NOT_INITIALIZED     = -100007, /**< Library not initialized */
    GENIEX_ERROR_COMMON_ALREADY_INITIALIZED = -100008, /**< Library already initialized; deinit first */
    GENIEX_ERROR_COMMON_AUTH                = -100009, /**< Hub rejected request; auth required (HTTP 401/403) */
    GENIEX_ERROR_COMMON_HUB_MODEL_NOT_FOUND = -100010, /**< Model not found on the remote hub (HTTP 404) */
    GENIEX_ERROR_COMMON_RATE_LIMITED        = -100011, /**< Hub rate limit exceeded (HTTP 429) */
    GENIEX_ERROR_COMMON_HUB_SERVER          = -100012, /**< Hub server error (HTTP 5xx) */
    GENIEX_ERROR_COMMON_NOT_SUPPORTED       = -100013, /**< Operation not supported */
    GENIEX_ERROR_COMMON_MANIFEST_PARSE      = -100014, /**< Failed to parse a manifest / index document */
    GENIEX_ERROR_COMMON_CHIPSET_UNAVAILABLE = -100015, /**< Requested chipset not available for this model */
    GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED = -100016, /**< Parameter not supported by this plugin */
    GENIEX_ERROR_COMMON_INSUFFICIENT_DISK_SPACE = -100017, /**< Not enough free disk space for the download */

    GENIEX_ERROR_COMMON_MODEL_LOAD    = -100201, /**< Model loading failed */
    GENIEX_ERROR_COMMON_MODEL_INVALID = -100203, /**< Invalid model format */

    GENIEX_ERROR_COMMON_PLUGIN_LOAD    = -100301, /**< Plugin loading failed */
    GENIEX_ERROR_COMMON_PLUGIN_INVALID = -100302, /**< Invalid plugin */

    /* ===== LLM ERRORS (200xxx) ===== */

    GENIEX_ERROR_LLM_TOKENIZATION_FAILED         = -200001, /**< Tokenization failed */
    GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH = -200004, /**< Context length exceeded */

    GENIEX_ERROR_LLM_GENERATION_FAILED          = -200101, /**< Text generation failed */
    GENIEX_ERROR_LLM_GENERATION_PROMPT_TOO_LONG = -200103, /**< Input prompt too long */

    /* ===== VLM ERRORS (201xxx) ===== */

    GENIEX_ERROR_VLM_IMAGE_LOAD   = -201001, /**< Image loading failed */
    GENIEX_ERROR_VLM_IMAGE_FORMAT = -201002, /**< Unsupported image format */

    GENIEX_ERROR_VLM_AUDIO_LOAD   = -201101, /**< Audio loading failed */
    GENIEX_ERROR_VLM_AUDIO_FORMAT = -201102, /**< Unsupported audio format */

    GENIEX_ERROR_VLM_GENERATION_FAILED   = -201201, /**< Multimodal generation failed */
    GENIEX_ERROR_VLM_PREFIX_REUSE_FAILED = -201202, /**< Cached VLM prefix cannot be reused */

    /* ===== ASR ERRORS (205xxx) ===== */

    GENIEX_ERROR_ASR_TRANSCRIPTION = -205001, /**< ASR transcription failed */
    GENIEX_ERROR_ASR_AUDIO_FORMAT  = -205002, /**< Unsupported ASR audio format */
    GENIEX_ERROR_ASR_LANGUAGE      = -205003, /**< Unsupported ASR language */

} geniex_ErrorCode;

/** Get error message string for error code */
GENIEX_API const char* geniex_get_error_message(const geniex_ErrorCode error_code);

/* ========================================================================== */
/*                              CORE TYPES & UTILITIES                         */
/* ========================================================================== */

/** Plugin Id string type - plain char* for plugin id
 * @ref geniex_get_device_list device must in list of plugin ids
 */
typedef const char* geniex_PluginId;

/** Path string type - plain char* for file paths */
typedef const char* geniex_Path;

typedef enum {
    GENIEX_LOG_LEVEL_TRACE, /* Trace messages */
    GENIEX_LOG_LEVEL_DEBUG, /* Debug messages */
    GENIEX_LOG_LEVEL_INFO,  /* Informational messages */
    GENIEX_LOG_LEVEL_WARN,  /* Warning messages */
    GENIEX_LOG_LEVEL_ERROR  /* Error messages */
} geniex_LogLevel;

/**
 * Unified HTP power/clock-management mode, shared by the qairt and
 * llama_cpp plugins. Callers resolve their own --power-mode alias string
 * into this enum before crossing the C ABI (geniex_ModelConfig.power_mode);
 * the plugins consume it as-is. Ordered lowest to highest power; values
 * match llama.cpp's htp_power_mode so the llama_cpp plugin can pass them
 * through without a remap table.
 */
typedef enum {
    GENIEX_POWER_MODE_LOW_POWER_SAVER            = 0,
    GENIEX_POWER_MODE_POWER_SAVER                = 1,
    GENIEX_POWER_MODE_HIGH_POWER_SAVER           = 2,
    GENIEX_POWER_MODE_LOW_BALANCED               = 3,
    GENIEX_POWER_MODE_BALANCED                   = 4,
    GENIEX_POWER_MODE_HIGH_PERFORMANCE           = 5,
    GENIEX_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE = 6,
    GENIEX_POWER_MODE_BURST                      = 7
} geniex_PowerMode;

/** Logging callback function type */
typedef void (*geniex_log_callback)(geniex_LogLevel, const char*);

/** Token callback for streaming generation */
typedef bool (*geniex_token_callback)(const char* token, void* user_data);

/** Input structure for saving KV cache */
typedef struct {
    geniex_Path path; /** Path to save the KV cache */
} geniex_KvCacheSaveInput;

/** Output structure for saving KV cache (empty for now) */
typedef struct {
    void* reserved; /** Reserved for future use, safe to set as NULL */
} geniex_KvCacheSaveOutput;

/** Input structure for loading KV cache */
typedef struct {
    geniex_Path path; /** Path to load the KV cache from */
} geniex_KvCacheLoadInput;

/** Output structure for loading KV cache (empty for now) */
typedef struct {
    void* reserved; /** Reserved for future use, safe to set as NULL */
} geniex_KvCacheLoadOutput;

/* ====================  Core Initialization  ================================ */

/**
 * @brief Initialize the ML C-Lib runtime, starting the life cycle of the library.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe.
 */
GENIEX_API int32_t geniex_init(void);

/** Plugin id create function type */
typedef geniex_PluginId (*geniex_plugin_id_func)();

/** Plugin instance create function type */
typedef void* (*geniex_create_plugin_func)();

/**
 * @brief Register a custom plugin with the ML C-Lib runtime.
 *
 * @param plugin_id_func[in]: The pointer to plugin create_id function.
 * @param create_func[in]: The pointer to plugin create function.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Thread-safe.
 */
GENIEX_API int32_t geniex_register_plugin(geniex_plugin_id_func plugin_id_func, geniex_create_plugin_func create_func);

/**
 * @brief Deinitialize the ML C-Lib runtime, ending the life cycle of the library.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe.
 */
GENIEX_API int32_t geniex_deinit(void);

/**
 * @brief Set custom logging callback function, call before init
 *
 * @param callback[in]: The callback function to set.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Thread-safe
 */
GENIEX_API int32_t geniex_set_log(geniex_log_callback callback);

/**
 * @brief Set the minimum level forwarded to the logging callback, call before init
 *
 * Also sets the QNN backend's log level in the qairt plugin; DEBUG and TRACE slow decode.
 * Default is GENIEX_LOG_LEVEL_TRACE. With no callback the plugin runs QNN at ERROR.
 *
 * @param level[in]: The minimum level to forward.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Thread-safe
 */
GENIEX_API int32_t geniex_set_log_level(geniex_LogLevel level);

/**
 * @brief Load the QAIRT runtime from `path` instead of the one bundled with the plugin
 *
 * Optional: a QAIRT runtime ships with the qairt plugin and is used by default, so
 * this is for running against another QAIRT version without rebuilding. Ignored by
 * other plugins.
 *
 * `path` may be either a QAIRT SDK root or a flat folder of QNN libraries; the
 * plugin tells them apart. Pass NULL or "" to go back to the bundled runtime.
 *
 * Call before geniex_init. The QNN libraries load once per process and are never
 * unloaded, so the runtime cannot be changed afterwards -- not even across a
 * geniex_deinit / geniex_init cycle, which leaves them resident. Once initialized
 * this returns GENIEX_ERROR_COMMON_ALREADY_INITIALIZED; run another QAIRT runtime
 * in a fresh process. Takes precedence over GENIEX_QAIRT_LIB.
 *
 * @param path[in]: Runtime directory, or NULL to unset. Copied; the caller keeps
 *                  ownership. Not validated here -- an unusable path fails model
 *                  creation with a message naming the layouts it looked for.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS, or
 *         GENIEX_ERROR_COMMON_ALREADY_INITIALIZED when called after geniex_init.
 *
 * @thread_safety: Not thread-safe against geniex_init.
 */
GENIEX_API int32_t geniex_set_qairt_runtime_path(const char* path);

/**
 * @brief Read back what geniex_set_qairt_runtime_path() stored
 *
 * @return Null-terminated UTF-8 string, "" when unset. Owned by the library; valid
 *         until the next geniex_set_qairt_runtime_path() call. Never NULL.
 *
 * @thread_safety: Not thread-safe against geniex_set_qairt_runtime_path().
 */
GENIEX_API const char* geniex_get_qairt_runtime_path(void);

/**
 * llama.cpp Hexagon engine selection. A field set to -1 inherits the process
 * environment, then the SDK default (W8A8 HMX for matmul, upstream's default
 * for flash attention, FWHT off). Other accepted values mirror
 * GGML_HEXAGON_MM_SELECT, GGML_HEXAGON_MM_FWHT and GGML_HEXAGON_FA_SELECT.
 *
 * Set this before geniex_init() (or, for an explicitly registered Android
 * plugin, before geniex_register_plugin()). The configuration is process-wide
 * because ggml-hexagon reads it once during backend registration.
 */
typedef struct {
    int32_t mm_select; /** -1 inherit; 0 off, 1 HVX, 2 FP16 HMX, 3 W8A8 HMX */
    int32_t mm_fwht;   /** -1 inherit; 0 off, 1 W8A8 block-32 FWHT */
    int32_t fa_select; /** -1 inherit; 0 off, 1 HVX, 2 FP16 HMX, 3 W8A8 HMX */
} geniex_LlamaCppHexagonConfig;

/** Store process-wide llama.cpp Hexagon engine controls. */
GENIEX_API int32_t geniex_set_llama_cpp_hexagon_config(const geniex_LlamaCppHexagonConfig* config);

/** Read the stored llama.cpp Hexagon engine controls. */
GENIEX_API int32_t geniex_get_llama_cpp_hexagon_config(geniex_LlamaCppHexagonConfig* config);

// clang-format off
/**
 * @brief Set the QAIRT per-operator profiling output path.
 * @param path[in]: Output path; NULL or "" disables profiling.
 * @return geniex_ErrorCode: GENIEX_SUCCESS.
 * @thread_safety: Call before model creation.
 */
GENIEX_API int32_t geniex_set_qairt_optrace_path(const char* path);

/**
 * @brief Read back the QAIRT optrace path.
 * @return Library-owned path, or "" when disabled. Never NULL.
 */
GENIEX_API const char* geniex_get_qairt_optrace_path(void);
// clang-format on

/**
 * @brief Simple wrapper around free() to free memory allocated by ML library functions
 *
 * @param ptr[in]: The pointer to free.
 *
 * @thread_safety: Thread-safe if called for different pointers.
 */
GENIEX_API void geniex_free(void* ptr);

/**
 * @brief Get Library Version
 *
 * @return Null-terminated UTF-8 string.
 *
 * @thread_safety: Thread-safe.
 */
GENIEX_API const char* geniex_version(void);

/**
 * @brief Get the version string reported by a registered plugin.
 *
 * Each plugin owns its own version (e.g. the QAIRT runtime version for
 * `qairt`, the llama.cpp build commit for `llama_cpp`). The SDK bridge
 * forwards to the plugin's `Plugin::version()` override so that
 * `libgeniex` itself does not need to link against any plugin-specific
 * runtime.
 *
 * @param plugin_id[in]: Plugin identifier (must be non-NULL).
 *
 * @return Null-terminated UTF-8 string owned by the plugin. Returns NULL
 *         when `plugin_id` is NULL or no matching plugin is registered.
 *
 * @thread_safety: Thread-safe.
 */
GENIEX_API const char* geniex_get_plugin_version(geniex_PluginId plugin_id);

/** Output structure containing the list of available plugins */
typedef struct {
    geniex_PluginId* plugin_ids;   /**< Array of plugin IDs (UTF-8) (caller must free with geniex_free) */
    int32_t          plugin_count; /**< Number of plugin IDs in the list */
} geniex_GetPluginListOutput;

/**
 * @brief Query the list of available plugins.
 *
 * @param output[out] Pointer to plugin list and count. caller must free with `geniex_free`.
 *
 * @return geniex_ErrorCode GENIEX_SUCCESS on success, negative value on failure.
 *
 * @thread_safety: Not thread-safe.
 *
 * @note The returned plugin_list TODO
 */
GENIEX_API int32_t geniex_get_plugin_list(geniex_GetPluginListOutput* output);

/** Input structure for querying available devices for a plugin */
typedef struct {
    geniex_PluginId plugin_id; /**< Plugin identifier */
} geniex_GetDeviceListInput;

/** Output structure containing the list of available devices */
typedef struct {
    // example: HTP0
    const char** device_ids;   /**< Array of device IDs  (caller must free with geniex_free when not null) */
    const char** device_names; /**< Array of device names  (caller must free with geniex_free when not null) */
    int32_t      device_count; /**< Number of device names in the list */
} geniex_GetDeviceListOutput;

/**
 * @brief Query the list of available devices for a given plugin.
 *
 * @param input[in]   Pointer to input structure specifying the plugin.
 * @param output[out] Pointer to output structure to receive device list and count.
 *
 * @return geniex_ErrorCode GENIEX_SUCCESS on success, negative value on failure.
 *
 * @thread_safety: Not thread-safe.
 *
 * @note The returned device_list TODO
 */
GENIEX_API int32_t geniex_get_device_list(const geniex_GetDeviceListInput* input, geniex_GetDeviceListOutput* output);

/**
 * Input for geniex_resolve_device.
 *
 * `mode` is a user-facing alias: one of "cpu", "gpu", "npu", "hybrid",
 * the empty string, or "auto" (both of which mean "let the SDK pick the
 * plugin's default"). Matching is case-insensitive; surrounding whitespace
 * is trimmed.
 *
 * `model_name` is an optional hint (may be NULL). It is currently
 * unused by the resolver and reserved for future model-specific
 * defaults.
 *
 * `ngl_default` is forwarded as the caller's preferred `n_gpu_layers`
 * and passes through unchanged for llama_cpp gpu / npu / hybrid. A
 * negative value means "all layers" to llama.cpp, so callers signal
 * "offload everything" (and "unset") with -1. `cpu` forces `ngl` to 0,
 * and qairt forces it to 0 (its plugin rejects any non-zero value).
 */
typedef struct {
    geniex_PluginId plugin_id;   /**< Plugin identifier (must be non-NULL) */
    const char*     model_name;  /**< Optional model name hint; NULL is OK */
    const char*     mode;        /**< User-facing alias; NULL / "" / "auto" → plugin default */
    int32_t         ngl_default; /**< Caller's default n_gpu_layers */
} geniex_ResolveDeviceInput;

/**
 * Output for geniex_resolve_device.
 *
 * `device_id` is the concrete string the SDK plugins expect (e.g.
 * "HTP0", "GPUOpenCL", "NPU"). It may be NULL, meaning "don't set
 * device_id on the create input" (the `cpu` and `hybrid` aliases for
 * llama_cpp). Callers that set the value onto a plugin input must copy
 * it and then free the output with `geniex_free` (see memory notes).
 *
 * `ngl` is the resolved `n_gpu_layers` value: `cpu` and qairt → 0;
 * llama_cpp gpu / npu / hybrid pass `ngl_default` through unchanged (a
 * negative value means "all layers" to llama.cpp).
 *
 * `warning` is non-NULL when the alias was coerced (e.g. qairt only has
 * an NPU device, so cpu/gpu/hybrid fall back to NPU with a warning).
 * Callers should surface the warning and continue — geniex_resolve_device
 * never returns an error for coerced modes.
 *
 * An error (GENIEX_ERROR_COMMON_INVALID_DEVICE) is returned only when
 * `mode` is a non-empty, non-"auto" string that is not one of the
 * documented aliases. Both `device_id` and `warning` are heap-allocated;
 * call `geniex_free` on each non-NULL pointer when done.
 */
typedef struct {
    char*   device_id; /**< Resolved device id; may be NULL (caller must free with geniex_free) */
    int32_t ngl;       /**< Resolved n_gpu_layers */
    char*   warning;   /**< Optional coercion warning; may be NULL (caller must free with geniex_free) */
} geniex_ResolveDeviceOutput;

/**
 * @brief Resolve a user-facing device alias into the concrete
 *        (device_id, n_gpu_layers) pair the SDK plugins expect.
 *
 * This is the single source of truth for the cpu / gpu / npu / hybrid
 * alias table. Language bindings (Go CLI, Python, Android/JNI) should
 * call this instead of reimplementing the mapping locally.
 *
 * @param input[in]   Non-NULL pointer to the input struct.
 * @param output[out] Non-NULL pointer to the output struct. On success,
 *                    `device_id` / `warning` may be heap-allocated and
 *                    must be freed by the caller with `geniex_free`.
 *
 * @return GENIEX_SUCCESS on success (including coerced aliases, where
 *         `warning` is populated). Returns GENIEX_ERROR_COMMON_INVALID_INPUT
 *         if `input` / `output` / `input->plugin_id` is NULL, or
 *         GENIEX_ERROR_COMMON_INVALID_DEVICE if `mode` is a non-empty
 *         string that is not a documented alias.
 *
 * @thread_safety: Thread-safe (pure function).
 */
GENIEX_API int32_t geniex_resolve_device(const geniex_ResolveDeviceInput* input, geniex_ResolveDeviceOutput* output);

/* ====================  Data Structures  ==================================== */

/** Profile data structure for performance metrics */
typedef struct {
    int64_t ttft;        /* Time to first token (us) */
    int64_t media_time;  /* Image/audio encoder time (us); 0 for text-only runs */
    int64_t prompt_time; /* Prefill time (us); includes media-token prefill, excludes encoder */
    int64_t decode_time; /* Token generation time (us) */

    int64_t prompt_tokens;       /* Prompt tokens evaluated in prefill (text + media tokens) */
    int64_t total_prompt_tokens; /* Full requested prompt tokens, including those reused from the KV cache */
    int64_t generated_tokens;    /* Number of generated tokens */

    double prefill_speed;  /* Prefill speed (tokens/sec) */
    double decoding_speed; /* Decoding speed (tokens/sec) */

    int64_t draft_n_total;    /* Speculative decoding: draft tokens generated (0 when disabled) */
    int64_t draft_n_accepted; /* Speculative decoding: draft tokens accepted by the target model */

    const char* stop_reason; /* Stop reason: "eos", "length", "user", "stop_sequence", "context_length" */
} geniex_ProfileData;

/**
 * A function call the model issued on a prior "assistant" turn.
 *
 * Chat templates need these structurally: many render a tool response only when
 * the preceding assistant message carries `tool_calls`, and match the response
 * back to the call by `id`. Flattening a call into assistant `content` text
 * drops the following "tool" message from the prompt entirely.
 */
typedef struct {
    const char* id;        /* Call id echoed by the matching "tool" message (optional, can be NULL) */
    const char* name;      /* Function name */
    const char* arguments; /* Function arguments as a JSON string */
} geniex_ToolCall;

/* ========================================================================== */
/*                              LANGUAGE MODELS (LLM)                          */
/* ========================================================================== */

typedef enum {
    GENIEX_GRAMMAR_TYPE_NONE = 0,
    GENIEX_GRAMMAR_TYPE_USER,
    GENIEX_GRAMMAR_TYPE_OUTPUT_FORMAT,
    GENIEX_GRAMMAR_TYPE_TOOL_CALLS,
} geniex_GrammarType;

typedef enum {
    GENIEX_GRAMMAR_TRIGGER_TYPE_TOKEN = 0,
    GENIEX_GRAMMAR_TRIGGER_TYPE_WORD,
    GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN,
    GENIEX_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL,
} geniex_GrammarTriggerType;

typedef struct {
    geniex_GrammarTriggerType trigger_type;
    char*                     value;
    int32_t                   token;
} geniex_GrammarTrigger;

/** Grammar and lazy-trigger metadata generated by chat-template application. */
typedef struct {
    geniex_GrammarType     grammar_type;
    char*                  grammar;
    bool                   lazy;
    char*                  generation_prompt;
    geniex_GrammarTrigger* triggers;
    int32_t                trigger_count;
    int32_t*               preserved_tokens;
    int32_t                preserved_token_count;
} geniex_ChatTemplateGrammar;

/** Bits for geniex_SamplerConfig.set_fields */
typedef enum {
    GENIEX_SAMPLER_FIELD_TEMPERATURE        = 1u << 0,
    GENIEX_SAMPLER_FIELD_TOP_P              = 1u << 1,
    GENIEX_SAMPLER_FIELD_TOP_K              = 1u << 2,
    GENIEX_SAMPLER_FIELD_MIN_P              = 1u << 3,
    GENIEX_SAMPLER_FIELD_REPETITION_PENALTY = 1u << 4,
    GENIEX_SAMPLER_FIELD_PRESENCE_PENALTY   = 1u << 5,
    GENIEX_SAMPLER_FIELD_FREQUENCY_PENALTY  = 1u << 6,
    GENIEX_SAMPLER_FIELD_SEED               = 1u << 7,
} geniex_SamplerField;

/**
 * Text generation sampling parameters.
 * A numeric field is used as given when it is non-zero or its geniex_SamplerField bit is in set_fields;
 * otherwise the plugin default applies. Set the bit to pass a literal 0 (temperature 0 = greedy).
 */
typedef struct {
    float                      temperature;        /* Sampling temperature (0.0-2.0) */
    float                      top_p;              /* Nucleus sampling parameter (0.0-1.0) */
    int32_t                    top_k;              /* Top-k sampling parameter */
    float                      min_p;              /* Minimum probability for nucleus sampling */
    float                      repetition_penalty; /* Penalty for repeated tokens */
    float                      presence_penalty;   /* Penalty for token presence */
    float                      frequency_penalty;  /* Penalty for token frequency */
    int32_t                    seed;               /* Random seed (-1 for random) */
    geniex_Path                grammar_path;       /* Optional grammar file path */
    const char*                grammar_string;     /* Optional grammar string (BNF-like format) */
    bool                       ignore_eos; /* Never sample EOS/EOG, so generation runs to max_tokens (llama_cpp only) */
    geniex_ChatTemplateGrammar chat_template_grammar; /* Optional auto-generated tool grammar */
    uint32_t                   set_fields; /* geniex_SamplerField bits for fields set explicitly, 0 included */
} geniex_SamplerConfig;

/** LLM / VLM generation configuration (IMPROVED: support multiple images and audios) */
typedef struct {
    int32_t               max_tokens;     /* Maximum tokens to generate */
    const char**          stop;           /* Array of stop sequences */
    int32_t               stop_count;     /* Number of stop sequences */
    geniex_SamplerConfig* sampler_config; /* Advanced sampling config */
    // --- Improved multimodal support ---
    geniex_Path* image_paths; /* Array of image paths for VLM (NULL if none) */
    int32_t      image_count; /* Number of images */
    geniex_Path* audio_paths; /* Array of audio paths for VLM (NULL if none) */
    int32_t      audio_count; /* Number of audios */
    // --- Context-length overflow handling (qcom-ai-hub/geniex#1197) ---
    /* qairt only; llama_cpp ignores this (it always context-shifts). When true,
     * evicts the oldest context tokens above sliding_window_n_keep instead of
     * erroring on context-length overflow. */
    bool    sliding_window;
    int32_t sliding_window_n_keep; /* Tokens to keep anchored when sliding (0 = plugin default of 4) */
} geniex_GenerationConfig;

/** LLM / VLM model configuration */
typedef struct {
    int32_t n_ctx;            // text context, 0 = from model
    int32_t n_threads;        // number of threads to use for generation
    int32_t n_threads_batch;  // number of threads to use for batch processing
    int32_t n_batch;          // logical maximum batch size that can be submitted to llama_decode
    int32_t n_ubatch;         // physical maximum batch size
    int32_t n_seq_max;        // max number of sequences (i.e. distinct states for recurrent models)
    int32_t n_gpu_layers;     // number of layers to offload to GPU, 0 = all layers on CPU

    geniex_Path chat_template_path;     // path to chat template file, optional
    const char* chat_template_content;  // content of chat template file, optional

    // Speculative decoding (llama_cpp only; ignored by qairt). Disabled when
    // spec_type is NULL/""/"none". One or comma-separated llama.cpp type names,
    // chained by llama.cpp's fixed priority:
    //   draft models: "draft-mtp", "draft-eagle3", "draft-simple", "draft-dflash",
    //     "draft-dspark", "draft-dflash2", "draft-lilicorr" (need spec_draft_model)
    //   self-speculative (no draft model): "ngram-simple", "ngram-map-k",
    //     "ngram-map-k4v", "ngram-mod", "ngram-cache"
    const char* spec_type;         // speculative type(s), "" / "none" = disabled
    geniex_Path spec_draft_model;  // draft GGUF for draft-* types ("" for ngram-*)
    int32_t     spec_n_max;        // max draft tokens per step (0 = plugin default of 3)
    int32_t     spec_n_min;        // min draft tokens per step (0 = llama.cpp default)
    float       spec_p_min;        // min greedy draft probability (0 = llama.cpp default)

    // HTP power/clock-management mode, shared by qairt and llama_cpp (ignored
    // by cpu/gpu). Callers resolve their own --power-mode alias string into
    // this enum (see sdk/include/power_mode_alias.h for C/C++ callers; Go /
    // Python / Android resolve natively). No implicit default: this field is
    // GENIEX_POWER_MODE_LOW_POWER_SAVER (0) if left zero-initialized, so set
    // it explicitly -- GENIEX_POWER_MODE_BURST when the user hasn't asked
    // for a specific mode.
    geniex_PowerMode power_mode;

    // GGUF loading (llama_cpp only; ignored by qairt). NULL / "" keeps the
    // plugin's per-platform default. Values match llama.cpp's --load-mode,
    // --lazy-mode and --no-repack.
    const char* load_mode;  // "none", "mmap", "mlock", "mmap+mlock", "dio", "auto"
    const char* lazy_mode;  // "off", "auto", "on" (on/auto need an mmap load mode)
    bool        no_repack;  // disable CPU weight repacking (llama.cpp extra buffer types)
} geniex_ModelConfig;

/* ====================  LLM Handle  ======================================== */
typedef struct geniex_LLM geniex_LLM; /* Opaque LLM handle */

/* ====================  Lifecycle Management  ============================== */
typedef struct {
    geniex_Path        model_path;     /** Path to the model file */
    geniex_Path        tokenizer_path; /** Path to the tokenizer file */
    geniex_ModelConfig config;         /** Model configuration */
    geniex_PluginId    plugin_id;      /** plugin to use for the model */
    const char*        device_id;      /** device to use for the model, NULL for default device */
} geniex_LlmCreateInput;

/**
 * @brief Create and initialize an LLM instance from model files
 *
 * @param input[in]: Input parameters for the LLM creation
 * @param out_handle[out]: Pointer to the LLM handle. Must be freed with geniex_llm_destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_llm_create(const geniex_LlmCreateInput* input, geniex_LLM** out_handle);

/**
 * @brief Destroy LLM instance and free associated resources
 *
 * @param handle[in]: The LLM handle to destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_llm_destroy(geniex_LLM* handle);

/**
 * @brief Reset LLM internal state (clear KV cache, reset sampling)
 *
 * @param handle[in]: The LLM handle to reset.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_llm_reset(geniex_LLM* handle);

/* ====================  KV-Cache Management  ============================== */

/**
 * @brief Save current KV cache state to file
 *
 * @param handle[in]: LLM handle
 * @param input[in]: Input parameters for saving KV cache
 * @param output[out]: Reserved struct for future use, safe to pass nullptr now
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_llm_save_kv_cache(
    geniex_LLM* handle, const geniex_KvCacheSaveInput* input, geniex_KvCacheSaveOutput* output);

/**
 * @brief Load KV cache state from file
 *
 * @param handle[in]: LLM handle
 * @param input[in]: Input parameters for loading KV cache
 * @param output[out]: Reserved struct for future use, safe to pass nullptr now
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_llm_load_kv_cache(
    geniex_LLM* handle, const geniex_KvCacheLoadInput* input, geniex_KvCacheLoadOutput* output);

/* ====================  Chat Template ================================== */

/** Chat message structure */
typedef struct {
    const char* role;    /* Message role: "user", "assistant", "system", "tool" */
    const char* content; /* Message content in UTF-8 */

    /* Tool calling. All optional — leave zeroed for plain chat turns. */
    geniex_ToolCall* tool_calls;      /* "assistant": calls issued this turn (may be NULL) */
    int32_t          tool_call_count; /* Number of elements in `tool_calls` */
    const char*      tool_call_id;    /* "tool": id of the call this responds to (may be NULL) */
    const char*      tool_name;       /* "tool": name of the function that ran (may be NULL) */

    const char* reasoning_content; /* Optional assistant thinking, separate from content (llama_cpp). */
} geniex_LlmChatMessage;

/** Input structure for applying chat template */
typedef struct {
    geniex_LlmChatMessage* messages;              /** Array of chat messages */
    int32_t                message_count;         /** Number of messages */
    const char*            tools;                 /** Tool JSON string (optional, can be NULL) */
    bool                   enable_thinking;       /** Enable thinking */
    bool                   add_generation_prompt; /** Add generation prompt */
    bool                   parallel_tool_calls;   /** llama_cpp: false caps tool calls at one; qairt ignores. */
} geniex_LlmApplyChatTemplateInput;

/** Output structure for applying chat template */
typedef struct {
    char*                      formatted_text;        /** Formatted chat text (caller must free with geniex_free) */
    geniex_ChatTemplateGrammar chat_template_grammar; /** Free each allocated member with geniex_free */
} geniex_LlmApplyChatTemplateOutput;

/**
 * @brief Apply chat template to messages
 *
 * @param handle[in]: LLM handle
 * @param input[in]: Input parameters for applying chat template
 * @param output[out]: Output data containing the formatted text
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_llm_apply_chat_template(
    geniex_LLM* handle, const geniex_LlmApplyChatTemplateInput* input, geniex_LlmApplyChatTemplateOutput* output);

/* ====================  Streaming Generation  ============================= */

/** Input structure for streaming text generation */
typedef struct {
    const char*                    prompt_utf8; /** The full chat history as UTF-8 string */
    const geniex_GenerationConfig* config;      /** Generation configuration (optional, can be nullptr) */
    geniex_token_callback          on_token;    /** Token callback function for streaming */
    void*                          user_data;   /** User data passed to callback (optional, can be nullptr) */

    /** Mutual exclusivity rules (checked in this priority order):
     *  - If input_embd is non-NULL and input_embd_count > 0, input_embd is used
     *    and input_ids / prompt_utf8 are ignored.
     *  - Else if input_ids is non-NULL and input_ids_count > 0, input_ids is used
     *    and prompt_utf8 is ignored.
     *  - Otherwise, prompt_utf8 must be provided.
     *  - Providing none of the three will result in GENIEX_ERROR_COMMON_INVALID_INPUT.
     *
     * Special tokens handling:
     *  When using input_ids or input_embd, the caller is responsible for including
     *  any special tokens (BOS/EOS) as needed. The API will not add them automatically.
     */
    /** Pre-tokenized input support (alternative to prompt_utf8) */
    const int32_t* input_ids;       /** Array of pre-tokenized token IDs (optional, can be nullptr) */
    int32_t        input_ids_count; /** Number of tokens in input_ids array */

    /** Pre-computed embedding input (alternative to prompt_utf8 / input_ids).
     *  Row-major [input_embd_count, input_embd_dim]. input_embd_dim must exactly
     *  match the model's expected input embedding width (see
     *  geniex_LlmModelInfo.embd_dim); a mismatch is GENIEX_ERROR_COMMON_INVALID_INPUT.
     *  Backends that cannot decode raw embeddings return
     *  GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED. */
    const float* input_embd;       /** Row-major embedding tensor (optional, can be nullptr) */
    int32_t      input_embd_count; /** Number of embedding rows (tokens) in input_embd */
    int32_t      input_embd_dim;   /** Width of each embedding row in input_embd */
} geniex_LlmGenerateInput;

/** Output structure for streaming text generation */
typedef struct {
    char*              full_text;    /** Complete generated text (caller must free with geniex_free) */
    geniex_ProfileData profile_data; /** Profiling data for the generation */
} geniex_LlmGenerateOutput;

/**
 * @brief Generate text with streaming token callback
 *
 * @param handle[in]: LLM handle
 * @param input[in]: Input parameters for streaming generation
 * @param output[out]: Output containing the complete generated text
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_llm_generate(
    geniex_LLM* handle, const geniex_LlmGenerateInput* input, geniex_LlmGenerateOutput* output);

/* ====================  Model Metadata  =================================== */

/** Static, plugin-reported metadata about the loaded LLM. All fields are
 *  zero-initialized by the bridge before the plugin populates them, so
 *  plugins that only know a subset can leave the rest at their default. */
typedef struct {
    int32_t vocab_size; /** Number of tokens in the model vocabulary (>=1 on success). */
    int32_t bos_token;  /** BOS token id, or -1 if the model has no BOS. */
    int32_t add_bos;    /** 1 = caller should prepend BOS at position 0 when feeding raw input_ids. */
    int32_t embd_dim;   /** Expected geniex_LlmGenerateInput.input_embd row width, or 0 if the
                         * plugin cannot report it / doesn't support embedding input. */
} geniex_LlmModelInfo;

/**
 * @brief Query static metadata about the loaded LLM (vocabulary, BOS handling).
 *
 * Cheap and side-effect free; safe to call many times. Intended for callers
 * that construct raw input_ids (e.g. benchmarks doing random-id prefill) and
 * therefore need vocab_size / bos_token without going through a tokenizer.
 *
 * @param handle[in]:  LLM handle.
 * @param output[out]: Filled-in metadata. Zero-initialized before the plugin populates it.
 *
 * @return geniex_ErrorCode:
 *   - GENIEX_SUCCESS                          on success.
 *   - GENIEX_ERROR_COMMON_NOT_INITIALIZED     when handle is NULL.
 *   - GENIEX_ERROR_COMMON_INVALID_INPUT       when output is NULL.
 *   - GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED when the plugin cannot report the metadata.
 *                                             Callers that need vocab_size must treat this
 *                                             as a hard failure.
 */
GENIEX_API int32_t geniex_llm_get_model_info(geniex_LLM* handle, geniex_LlmModelInfo* output);

/* ====================  Forward Logits  =================================== */

/** Input for a single non-autoregressive forward pass.
 *
 * Provide either pre-tokenized input_ids or prompt_utf8. If input_ids is
 * non-NULL and input_ids_count > 0 it is used and prompt_utf8 is ignored,
 * matching geniex_LlmGenerateInput. Providing neither is invalid.
 *
 * With input_ids the caller owns any special tokens (BOS/EOS); none are added
 * automatically. With prompt_utf8 the plugin tokenizes the text the same way
 * geniex_llm_generate does, adding the model's special tokens. */
typedef struct {
    const int32_t* input_ids;       /** Pre-tokenized token IDs (optional if prompt_utf8 is set). */
    int32_t        input_ids_count; /** Token count (>= 1 when input_ids is used). */
    bool           all_positions;   /** false: last token's row only. true: every position. */
    int32_t        top_n;           /** 0: full vocab per row. >0: keep only the top-N logits per row. */
    const char*    prompt_utf8;     /** UTF-8 prompt to tokenize (optional, can be NULL). */
} geniex_LlmForwardLogitsInput;

/** Output of geniex_llm_forward_logits. Zero-initialized by the bridge before
 *  the plugin populates it.
 *
 *  Row-major [n_rows, row_width]. When top_n == 0 the columns are the full
 *  vocabulary (row_width == vocab_size) and token_ids is NULL — column index is
 *  the token id. When top_n > 0 each row holds its top row_width logits sorted
 *  descending, and token_ids[r * row_width + c] is the corresponding token id. */
typedef struct {
    float*   logits;     /** Caller frees with geniex_free. */
    int32_t* token_ids;  /** NULL when top_n == 0; else [n_rows, row_width]; caller frees with geniex_free. */
    int32_t  n_rows;     /** all_positions ? token count (input_ids_count, or the tokenized prompt length) : 1. */
    int32_t  row_width;  /** top_n > 0 ? min(top_n, vocab_size) : vocab_size. */
    int32_t  vocab_size; /** Full vocabulary size, regardless of top_n. */
} geniex_LlmForwardLogitsOutput;

/**
 * @brief Run a single forward pass and return raw logits (no sampling, no decode loop).
 *
 * Runs the prefill path against a fresh KV cache and reads the LM-head output
 * directly, for on-target accuracy metrics (perplexity, MMLU, MMMU) that score
 * logits rather than generate text. Does not disturb geniex_llm_generate's
 * sampler/KV state. Not all plugins support this; those that don't return
 * GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED.
 *
 * With input->top_n > 0 the raw per-row logits are reduced to their top-N (by
 * descending logit) before returning: output->logits and output->token_ids are
 * both [n_rows, row_width] and row_width == min(top_n, vocab_size). This keeps
 * all-positions output small (full vocab per row is hundreds of MB).
 *
 * @param handle[in]:  LLM handle.
 * @param input[in]:   Pre-tokenized input_ids or a prompt_utf8 string, and the all_positions flag.
 * @param output[out]: Filled-in logits buffer (caller frees output->logits with geniex_free).
 *
 * @return geniex_ErrorCode:
 *   - GENIEX_SUCCESS                              on success.
 *   - GENIEX_ERROR_COMMON_NOT_INITIALIZED         when handle is NULL / model not ready.
 *   - GENIEX_ERROR_COMMON_INVALID_INPUT           when input/output is NULL or no input_ids / prompt_utf8 is set.
 *   - GENIEX_ERROR_LLM_TOKENIZATION_FAILED        when prompt_utf8 cannot be tokenized or yields no tokens.
 *   - GENIEX_ERROR_COMMON_PARAM_NOT_SUPPORTED     when the plugin cannot produce logits.
 *   - GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH when input_ids exceeds the max context length.
 */
GENIEX_API int32_t geniex_llm_forward_logits(
    geniex_LLM* handle, const geniex_LlmForwardLogitsInput* input, geniex_LlmForwardLogitsOutput* output);

/** One decision option. key_is_bool preserves boolean choice values; predicate
 * option keys must be the strings "true" and "false". Strings are caller-owned. */
typedef struct {
    const char* key;
    bool        key_is_bool;
    const char* description; /** NULL when absent. */
} geniex_DecideOption;

/** One decision question. type is "predicate", "choice", or "score";
 * id may be NULL to use a generated id. Arrays and strings are caller-owned. */
typedef struct {
    const char*                id;
    const char*                question_type;
    const char*                instructions;
    const geniex_DecideOption* options;
    int32_t                    option_count;
} geniex_DecideQuestion;

/** Shared metadata-driven decision request. state is plain UTF-8 text; callers
 * may serialize structured state to JSON text before passing it. The SDK
 * renders the state and questions through the model's systemone template. */
typedef struct {
    const char*                  state;
    const geniex_DecideQuestion* questions;
    int32_t                      question_count;
    int32_t                      question_index;
    const char* const*           image_paths;
    int32_t                      image_count;
    const char* const*           audio_paths;
    int32_t                      audio_count;
} geniex_DecideInput;

typedef struct {
    float*  logits; /** Raw logit per original option, or NULL when probabilities are returned. */
    int32_t option_count;
    int32_t input_tokens;  /** Total prompt and media tokens evaluated. */
    float   temperature;   /** Resolved decision temperature. */
    char*   decision_type; /** Model metadata type, caller frees with geniex_free. */
    float*
        probabilities; /** Calibrated option probabilities for multi-pass decisions; caller frees with geniex_free. */
} geniex_DecideOutput;

GENIEX_API int32_t geniex_llm_decide(geniex_LLM* handle, const geniex_DecideInput* input, geniex_DecideOutput* output);

/* ========================================================================== */
/*                              MULTIMODAL MODELS (VLM)                          */
/* ========================================================================== */

typedef struct {
    const char* type;  // "text", "image", "audio", … (null-terminated UTF-8)
    const char* text;  // payload: the actual text, URL, or special token
} geniex_VlmContent;

/* ---------- Message ---------- */
typedef struct {
    const char*        role;           // "user", "assistant", "system", "tool", …
    geniex_VlmContent* contents;       // dynamically-allocated array (may be NULL)
    int64_t            content_count;  // number of elements in `contents`

    // Tool calling. All optional — leave zeroed for plain chat turns.
    geniex_ToolCall* tool_calls;       // "assistant": calls issued this turn (may be NULL)
    int32_t          tool_call_count;  // number of elements in `tool_calls`
    const char*      tool_call_id;     // "tool": id of the call this responds to (may be NULL)
    const char*      tool_name;        // "tool": name of the function that ran (may be NULL)

    const char* reasoning_content;  // Optional assistant thinking, separate from contents (llama_cpp).
} geniex_VlmChatMessage;

typedef struct geniex_VLM geniex_VLM; /* Opaque VLM handle */

/* ====================  Lifecycle Management  ============================== */

typedef struct {
    geniex_Path        model_path;     /** Path to the model file */
    geniex_Path        mmproj_path;    /** Path to the mmproj file */
    geniex_ModelConfig config;         /** Model configuration */
    geniex_PluginId    plugin_id;      /** Plugin to use for the model */
    const char*        device_id;      /** device to use for the model */
    const char*        vit_device_id;  /** optional device override for the vision encoder */
    geniex_Path        tokenizer_path; /** Path to the tokenizer file */
} geniex_VlmCreateInput;

/**
 * @brief Create and initialize a VLM instance from model files
 *
 * @param input[in]: Input parameters for the VLM creation
 * @param out_handle[out]: Pointer to the VLM handle. Must be freed with geniex_vlm_destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_vlm_create(const geniex_VlmCreateInput* input, geniex_VLM** out_handle);

/**
 * @brief Destroy VLM instance and free associated resources
 *
 * @param handle[in]: The VLM handle to destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_vlm_destroy(geniex_VLM* handle);

/**
 * @brief Reset VLM internal state (clear KV cache, reset sampling)
 *
 * @param handle[in]: The VLM handle to reset.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_vlm_reset(geniex_VLM* handle);

/* ====================  Text Generation  ================================== */

/** Input structure for applying VLM chat template */
typedef struct {
    geniex_VlmChatMessage* messages;        /** Array of chat messages */
    int32_t                message_count;   /** Number of messages */
    const char*            tools;           /** Tool JSON string (optional, can be NULL) */
    bool                   enable_thinking; /** Enable thinking */

    // deepseek-ocr
    bool grounding;           /** Enable grounding (Add grounding token) */
    bool parallel_tool_calls; /** llama_cpp: false caps tool calls at one; qairt ignores. */
} geniex_VlmApplyChatTemplateInput;

/** Output structure for applying VLM chat template */
typedef struct {
    char*                      formatted_text;        /** Formatted chat text (caller must free with geniex_free) */
    geniex_ChatTemplateGrammar chat_template_grammar; /** Free each allocated member with geniex_free */
} geniex_VlmApplyChatTemplateOutput;

/**
 * @brief Apply chat template to messages
 *
 * @param handle[in]: VLM handle
 * @param input[in]: Input parameters for applying chat template
 * @param output[out]: Output data containing the formatted text
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_vlm_apply_chat_template(
    geniex_VLM* handle, const geniex_VlmApplyChatTemplateInput* input, geniex_VlmApplyChatTemplateOutput* output);

/* ====================  Capability Query  ================================== */

/** Modalities the loaded VLM (mmproj) reports as supported. */
typedef struct {
    bool supports_vision; /** Model can consume image inputs */
    bool supports_audio;  /** Model can consume audio inputs */
} geniex_VlmCapabilities;

/**
 * @brief Query the VLM for which input modalities its mmproj supports.
 *
 * For plugins that do not expose modality probes (e.g. QAIRT), both flags
 * default to false. For llama.cpp this reflects `mtmd_support_vision/audio`.
 *
 * @param handle[in]:  VLM handle
 * @param output[out]: Filled-in capability flags
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_vlm_get_capabilities(geniex_VLM* handle, geniex_VlmCapabilities* output);

GENIEX_API int32_t geniex_vlm_decide(geniex_VLM* handle, const geniex_DecideInput* input, geniex_DecideOutput* output);

/* ====================  Streaming Generation  ============================= */

/** Input structure for VLM streaming text generation */
typedef struct {
    const char*                    prompt_utf8; /** The full chat history as UTF-8 string */
    const geniex_GenerationConfig* config;      /** Generation configuration (optional, can be nullptr) */
    geniex_token_callback          on_token;    /** Token callback function for streaming */
    void*                          user_data;   /** User data passed to callback (optional, can be nullptr) */
} geniex_VlmGenerateInput;

/** Output structure for VLM streaming text generation */
typedef struct {
    char*              full_text;    /** Complete generated text (caller must free with geniex_free) */
    geniex_ProfileData profile_data; /** Profiling data for the generation */
} geniex_VlmGenerateOutput;

/**
 * @brief Generate text with streaming token callback
 *
 * @param handle[in]: VLM handle
 * @param input[in]: Input parameters for streaming generation
 * @param output[out]: Output containing the complete generated text
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 */
GENIEX_API int32_t geniex_vlm_generate(
    geniex_VLM* handle, const geniex_VlmGenerateInput* input, geniex_VlmGenerateOutput* output);

/* ========================================================================== */
/*                              SPEECH RECOGNITION (ASR)                       */
/* ========================================================================== */

/** ASR transcription configuration */
typedef struct {
    const char* timestamps; /** "none" (default when NULL), "segment" or "word" */
    int32_t     beam_size;  /** Beam search width; 0 = plugin default, 1 = greedy */
} geniex_AsrConfig;

/** ASR transcription result. Every array has unit_count entries, except timestamps (2 * unit_count). */
typedef struct {
    char*   transcript; /** Full transcript (UTF-8, caller must free with geniex_free) */
    char**  unit_texts; /** Text of each segment or word (array and entries: caller must free with geniex_free) */
    float*  timestamps; /** [start, end] in seconds for each unit (caller must free with geniex_free) */
    float*  confidence_scores; /** Mean token probability of each unit (caller must free with geniex_free) */
    int32_t unit_count;        /** Number of units; 0 when timestamps is "none" */
} geniex_AsrResult;

typedef struct geniex_ASR geniex_ASR; /* Opaque ASR handle */

/* ====================  Lifecycle Management  ============================== */

typedef struct {
    geniex_Path        model_path; /** Path to the model file */
    geniex_ModelConfig config;     /** Model configuration */
    geniex_PluginId    plugin_id;  /** Plugin to use for the model */
    const char*        device_id;  /** Device to use for the model, NULL for the default device */
} geniex_AsrCreateInput;

/**
 * @brief Create and initialize an ASR instance from a model file
 *
 * @param input[in]: Input parameters for the ASR creation
 * @param out_handle[out]: Pointer to the ASR handle. Must be freed with geniex_asr_destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_asr_create(const geniex_AsrCreateInput* input, geniex_ASR** out_handle);

/**
 * @brief Destroy ASR instance and free associated resources
 *
 * @param handle[in]: The ASR handle to destroy.
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_asr_destroy(geniex_ASR* handle);

/* ====================  Transcription  ===================================== */

typedef struct {
    geniex_Path             audio_path; /** Path to the audio file (WAV, MP3 or FLAC) */
    const char*             language;   /** ISO 639-1 code, or NULL / "auto" to detect */
    const geniex_AsrConfig* config;     /** Transcription configuration (optional, can be nullptr) */
} geniex_AsrTranscribeInput;

typedef struct {
    geniex_AsrResult   result;       /** Transcription result */
    geniex_ProfileData profile_data; /** Profiling data for the transcription */
} geniex_AsrTranscribeOutput;

/**
 * @brief Transcribe an audio file to text
 *
 * @param handle[in]: ASR handle
 * @param input[in]: Input parameters for transcription
 * @param output[out]: Output data containing the transcription result
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Not thread-safe
 */
GENIEX_API int32_t geniex_asr_transcribe(
    geniex_ASR* handle, const geniex_AsrTranscribeInput* input, geniex_AsrTranscribeOutput* output);

/* ====================  Language Management  ============================== */

typedef struct {
    void* reserved; /** Reserved for future use, safe to set as NULL */
} geniex_AsrListSupportedLanguagesInput;

typedef struct {
    const char** language_codes; /** Supported ISO 639-1 codes (array: caller must free with geniex_free; entries are
                                    static) */
    int32_t language_count;      /** Number of supported languages */
} geniex_AsrListSupportedLanguagesOutput;

/**
 * @brief Get the list of languages the ASR model can transcribe
 *
 * @param handle[in]: ASR handle
 * @param input[in]: Input parameters for the language list query
 * @param output[out]: Output data containing the supported language codes
 *
 * @return geniex_ErrorCode: GENIEX_SUCCESS on success, negative on failure.
 *
 * @thread_safety: Thread-safe
 */
GENIEX_API int32_t geniex_asr_list_supported_languages(const geniex_ASR* handle,
    const geniex_AsrListSupportedLanguagesInput* input, geniex_AsrListSupportedLanguagesOutput* output);

#ifdef __cplusplus
} /* extern "C" */
#endif
