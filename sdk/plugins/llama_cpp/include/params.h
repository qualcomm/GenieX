// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>
#include <vector>

#include "chat.h"          // common_chat_msg
#include "common.h"        // common_params_sampling
#include "geniex.h"        // geniex_ModelConfig
#include "ggml-backend.h"  // ggml_backend_dev_t
#include "ggml-cpu.h"      // ggml_threadpool_params
#include "llama.h"         // llama_model_params, llama_context_params

namespace geniex {

// Coarse compute target after device alias resolution (sdk/src/device.cpp).
// Drives per-(platform, device) defaults across all the build_* mappers
// below; mirrors test-llama.cpp's compute_configs.py ComputeUnit. HTP covers
// both the pinned `npu` alias and the `hybrid` per-tensor scheduler — they
// share the same upstream tuning.
enum class Device { CPU, GPU, NPU };

std::optional<std::vector<ggml_backend_dev_t>> resolve_devices(const char* device_id);

// True on IQ9 (QCS9075).
bool iq9_host();

// True on Nord (SA8797P / QAM8797P), which has four NSPs.
bool nord_host();

// Default GGML_HEXAGON_DEVICES on Android: two sessions, or two four-NSP row-split devices on Nord.
const char* android_hexagon_devices();

// True on SM8650 (Snapdragon 8 Gen 3).
bool sm8650_host();

// Default GGML_HEXAGON_DEVICES on Linux (non-Android) hosts. Dual-NPU targets get two devices that each row-split
// across both NPUs; IQ9 (QCS9075) additionally exposes the layer-split devices for select_npu_layer_split, and IQ8
// (QCS8275) four sessions on its one NPU.
const char* linux_hexagon_devices();

// True when GGML_HEXAGON_DEVICES is the IQ9 default layout from linux_hexagon_devices().
bool iq9_hexagon_layout();

// Defaults that go with an IQ9 / IQ8 layer split. tensor_split is empty (even split) or llama_max_devices() long, and
// must outlive the load since mpar.tensor_split points into it. no_host is set for models with per-layer embeddings
// (Gemma4-E2B/E4B), too large for the first session's HTP host buffer.
struct NpuLayerSplit {
    bool               no_host = false;
    std::vector<float> tensor_split;
};

// IQ9 / IQ8: one HTP session cannot map a larger model (IQ9 from 2 GiB, IQ8 from 3 GiB), so it fails to load on the
// default HTP0. When the caller asked for plain `npu` (selection is just HTP0) and the board's default layout is in
// effect, replace the selection with a layer split sized to the model file, and return the tensor split / host-buffer
// setting that go with it. Leaves explicit device lists alone.
NpuLayerSplit select_npu_layer_split(std::vector<ggml_backend_dev_t>& selection, const char* model_path);

// Per-layer embeddings (Gemma4-E2B/E4B, 1.5-2.7 GiB) stay on the CPU (mpar.no_host) where one HTP session cannot map
// them in its host buffer next to the weights: on SM8650 for any such model, elsewhere from 4 GiB (Gemma4-E4B on X
// Elite: fastrpc_mmap fails at warmup). Smaller ones keep the host buffer, which prefills faster.
bool per_layer_embd_no_host(const char* model_path);

class Threadpools;

// warmup_context(), retrying at a smaller ubatch. HTP buffers are mapped on first use, so a compute buffer that does
// not fit next to the weights only fails here (e.g. Gemma4-26B on X2 Elite at 1024). On NPU with n_ubatch unset, warm
// up with a full ubatch of tokens, and on failure recreate ctx at half the ubatch (down to 128) and retry; otherwise
// rethrow. ctx is replaced in place, so it stays the live context even when this throws; false if recreating it failed
// (ctx is then nullptr).
bool warmup_with_ubatch_fallback(llama_model* model, llama_context*& ctx, llama_context_params& cpar,
    const geniex_ModelConfig& config, Device device, const Threadpools& pools);

// Set mpar.devices from a resolve_devices() result. selection may be filled in place and must outlive the load,
// since mpar.devices points into it.
// - CPU load, no explicit device: empty (null-terminated) list. Left unset, llama.cpp enumerates every GPU-type
//   device (OpenCL, HTP0, HTP1) and initialises a backend, so a FastRPC session, for each though nothing is offloaded.
// - Other load (e.g. hybrid), no explicit device, more than one HTP registered: llama.cpp's default would layer-split
//   across HTP0 and the spare HTP1 that is only meant for the mmproj, and a second session cannot be created on some
//   targets (SM8850: error 0x73). List the default devices minus the spare HTPs so the LM stays on HTP0.
void apply_device_selection(llama_model_params& mpar, std::vector<ggml_backend_dev_t>& selection, Device device);

// Pick the mmproj (vision/audio encoder) device given the LM's resolved
// device list. When the LM runs on HTP, sharing its session with the mmproj
// hits a fastrpc_mmap/session-contention failure on some HTP targets (e.g.
// IQ9/QCS9075) as soon as the encoder allocates its own compute buffer, even
// though neither side is short on memory alone. Prefer a distinct HTP
// session (GGML_HEXAGON_DEVICES must expose more than one) for the mmproj;
// fall back to sharing the LM's device when no other HTP session exists.
ggml_backend_dev_t resolve_vision_device(const std::vector<ggml_backend_dev_t>& lm_devices);

// Reverse-classify a resolved device selection. Mirrors the alias table in
// sdk/src/device.cpp:
//   cpu    -> n_gpu_layers == 0                     -> CPU
//   gpu    -> device_id starts with "GPU"           -> GPU
//   npu    -> device_id starts with "HTP"           -> HTP
//   hybrid -> empty device_id, ngl != 0             -> HTP
Device classify_device(const char* device_id, int n_gpu_layers);

// Map a caller's config to llama params, filling each unset (0) field from the
// plugin defaults. build_context_params resolves n_ctx (default differs between
// LLM at 4096 and VLM at 16384) plus n_batch / n_ubatch / n_seq_max, and defaults
// n_threads / n_threads_batch to common_cpu_get_num_math() — matching upstream
// llama-bench/llama-cli — except that Windows NPU caps decode n_threads at 4
// and Windows CPU leaves one core in eight free.
// Callers may still override via ModelConfig's n_threads/n_threads_batch.
// build_model_params reads n_gpu_layers and the GGUF loading options, returning
// nullopt for an unrecognized load_mode / lazy_mode. Device selection and
// tensor-buffer overrides stay at the call site.
//
// spec is the parsed speculative config (nullptr when disabled, and always
// nullptr for the draft context itself): a target context that drafts needs
// n_max recurrent-state snapshots to roll back rejected drafts and one logits
// row per drafted token. Mirrors common_context_params_to_llama +
// server_output_limits.
//
// output_reservation controls how many output rows the graph reserves. Batch
// keeps llama.cpp's default of n_batch rows for callers that may request every
// position's logits. LastPerSequence reserves one row per sequence for
// generation and decision paths that only read the last row.
enum class OutputReservation { Batch, LastPerSequence };

std::optional<llama_model_params> build_model_params(const geniex_ModelConfig& config, Device device);
llama_context_params build_context_params(const geniex_ModelConfig& config, int32_t n_ctx_default, Device device,
    const common_params_speculative* spec = nullptr, OutputReservation output_reservation = OutputReservation::Batch);

// Parse spec_type / spec_n_* into llama.cpp's own speculative params. Returns
// nullopt when speculative decoding is disabled or no type name resolves.
std::optional<common_params_speculative> build_speculative_params(const geniex_ModelConfig& config);

// Build threadpool tuning (cpumask / strict / poll) for a given thread count
// on the given target device. Returned struct is what ggml_threadpool_new
// accepts.
ggml_threadpool_params build_threadpool_params(int n_threads, Device device);
common_params_sampling build_sampling_params(const geniex_SamplerConfig* cfg);
bool copy_chat_template_grammar(const common_params_sampling& sampling, geniex_ChatTemplateGrammar* output);
void free_chat_template_grammar(geniex_ChatTemplateGrammar* grammar);

// Like common_init_from_model: one throwaway decode maps lazily-mapped backend buffers at load, not in the first
// request. Decodes at least n_tokens_min tokens (clamped to n_batch and n_ctx), since some buffers scale with it.
void warmup_context(const llama_model* model, llama_context* ctx, uint32_t n_tokens_min = 0);

// Copy the FFI tool-calling fields of a chat message onto a common_chat_msg.
// Templates need tool_calls structurally, not as assistant text: most render a
// "tool" message only from the tool_calls of the assistant turn before it
// (matched by id), so dropping them drops the tool result from the prompt.
void apply_tool_fields(common_chat_msg& msg, const geniex_ToolCall* tool_calls, int32_t tool_call_count,
    const char* tool_call_id, const char* tool_name);

}  // namespace geniex
