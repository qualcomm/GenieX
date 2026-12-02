# Hexagon HMX and FWHT

Checked against vendored llama.cpp `ee4671584cbb7da8a281e7ee846c61083fb63f58`, which matched upstream master on December 2, 2026. The controls come from [the Snapdragon backend documentation](../../../third-party/llama.cpp/docs/backend/snapdragon/README.md), [the runner](../../../third-party/llama.cpp/scripts/snapdragon/run.py), and [backend registry initialization](../../../third-party/llama.cpp/ggml/src/ggml-hexagon/ggml-hexagon.cpp).

| Matmul mode | `run.py` options | Environment / C API process settings |
|---|---|---|
| FP16 HMX | `--hex-mm-select 2 --hex-mm-fwht 0` | `GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_MM_FWHT=0` |
| W8A8 HMX, 2K groups | `--hex-mm-select 3 --hex-mm-fwht 0` | `GGML_HEXAGON_MM_SELECT=3 GGML_HEXAGON_MM_FWHT=0` |
| W8A8 HMX, 2K groups + FWHT | `--hex-mm-select 3 --hex-mm-fwht 1` | `GGML_HEXAGON_MM_SELECT=3 GGML_HEXAGON_MM_FWHT=1` |

The current defaults are HMX enabled (`GGML_HEXAGON_NHMX=1`), W8A8 matmul (`MM_SELECT=3`), FWHT off, runtime weight repacking on (`RT_REPACK=1`), and FP16 internal tensor lowering (`OPLOWER=1`). The model remains its original GGUF quantization; W8A8 weights and activations are prepared at runtime. Eligible operations use W8A8; unsupported shapes and operations requesting F32 accumulation can use FP16 HMX or other fallbacks.

The "2K" is the fixed 2048-element K quantization group in [matmul-ops.h](../../../third-party/llama.cpp/ggml/src/ggml-hexagon/htp/matmul-ops.h), independent of `n_ubatch`. FWHT applies an online block-32 rotation before quantization. Matmul batches with `M <= 4` use HVX, so these switches primarily affect prompt evaluation.

Flash attention is controlled separately by `GGML_HEXAGON_FA_SELECT` / `--hex-fa-select`: `2` selects FP16 HMX and `3` prefers W8A8 HMX. FP16 KV storage does not imply FP16 attention computation. Keep this setting constant when comparing matmul modes; use `FA_SELECT=2` as well as `MM_SELECT=2` when measuring FP16 HMX for both engines. The recipes inherit attention settings, including upstream's FP16 default on v73 hardware with multiple sessions. `GGML_HEXAGON_OPLOWER=0` keeps eligible internal tensors in FP32, independently of KV cache storage.

## llama.cpp commands

From the llama.cpp checkout, with the package already installed on IQ9:

```bash
cd third-party/llama.cpp

# Replace these with the paths and original prompt on the target.
HMX_MODEL=/path/to/gemma-4-E2B-q4-qat.gguf
HMX_PROMPT=/path/to/prompt-4k.txt
HMX_TARGET=linux:user@iq9
HMX_UBATCH=128

run_hmx() {
    python3 scripts/snapdragon/run.py --target "$HMX_TARGET" \
        --devices 'HTP0[0-1]' --hex-nhmx 1 \
        --hex-mm-select "$1" --hex-mm-fwht "$2" \
        --hex-oplower 1 --hex-rt-repack 1 \
        --hex-power-mode burst -- \
        llama-cli -m "$HMX_MODEL" -f "$HMX_PROMPT" \
        -ngl 99 -c 32768 -b 2048 -ub "$HMX_UBATCH" \
        -fa on -ctk f16 -ctv f16 -n 128 --no-conversation
}

run_hmx 2 0  # FP16 HMX matmul
run_hmx 3 1  # W8A8 HMX + FWHT
run_hmx 3 0  # W8A8 HMX
```

For a Linux device reached through ADB, set `HMX_TARGET=linux:adb`. The runner converts the registration layout `HTP0[0-1]` to the model's device name `HTP0`; bracket notation belongs to `GGML_HEXAGON_DEVICES`, not `llama_model_params.devices`.

These reconstruct the engine settings, context, KV type and generation limit. The reported 841.52 / 667.27 / 610.39 ms prompt timings cannot establish the original microbatch, attention engine, thread count, polling mode, or exact prompt. Use the original values for a timing reproduction. `128` is GenieX's existing Linux NPU microbatch default; increase it explicitly only after verifying buffer allocation and output quality on the target.

## GenieX C API benchmark

Build and install the SDK with a Snapdragon preset as described in [the build instructions](../../../notes/build.md). The `geniex-bench` target is enabled by those presets. After installing, run on IQ9 from the package directory:

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GENIEX_PLUGIN_PATH="$PWD/lib"
export GGML_HEXAGON_DEVICES='HTP0[0-1]'
export GGML_HEXAGON_NHMX=1
export GGML_HEXAGON_RT_REPACK=1
export GGML_HEXAGON_OPLOWER=1

HMX_MODEL=/path/to/gemma-4-E2B-q4-qat.gguf
HMX_PROMPT=/path/to/prompt-4k.txt

bench_hmx() {
    ./bin/geniex-bench --plugin llama_cpp --device npu --device-id HTP0 \
        -m "$HMX_MODEL" --prompt-file "$HMX_PROMPT" \
        -c 32768 -ub 128 -n 128 -r 5 --power-mode burst \
        --hex-mm-select "$1" --hex-mm-fwht "$2"
}

bench_hmx 2 0
bench_hmx 3 1
bench_hmx 3 0
```

`geniex-bench` writes these options to the environment before `geniex_init()` and drives `geniex_llm_create()` / `geniex_llm_generate()`. Omitted engine options preserve the caller's environment and upstream defaults. They apply to the whole process, including every matrix cell. Compare profiles using separate invocations.

`--prompt-file` uses the file verbatim; add `--chat-template` if the original run templated it. Without a prompt file, `-p 3912` gives exactly 3912 random input token IDs, useful for throughput testing but a different workload. The SDK uses FP16 K and V cache defaults and enables flash attention on NPU. `-ub` changes the existing `geniex_ModelConfig.n_ubatch` field; the logical batch remains the SDK default of 2048. Keeping `-ub 0` allows its model-specific defaults and allocation fallback.

Explicit `GGML_HEXAGON_DEVICES='HTP0[0-1]'` reproduces the single logical dual-NPU device. Without that override, GenieX uses its IQ9 layout with additional virtual sessions and may layer-split larger model files. A VLM should retain a spare logical device for its projector, for example `HTP0[0-1:0],HTP1[0-1:1]`; the commands above are text-only.

## C application setup

Use the same environment controls before the first `geniex_init()` or any plugin/device discovery. The Hexagon registry reads them once; model recreation or session reacquisition does not reread them. On Windows use `_putenv_s` instead of `setenv`.

```c
#include <stdlib.h>
#include <geniex.h>

/* Return the loaded handle to the caller, who calls geniex_llm_destroy(). */
int32_t create_hmx_model(const char* path, geniex_LLM** handle) {
    if (setenv("GGML_HEXAGON_DEVICES", "HTP0[0-1]", 1) != 0 ||
        setenv("GGML_HEXAGON_NHMX", "1", 1) != 0 ||
        setenv("GGML_HEXAGON_MM_SELECT", "3", 1) != 0 ||
        setenv("GGML_HEXAGON_MM_FWHT", "1", 1) != 0 ||
        setenv("GGML_HEXAGON_RT_REPACK", "1", 1) != 0 ||
        setenv("GGML_HEXAGON_OPLOWER", "1", 1) != 0) {
        return GENIEX_ERROR_COMMON_UNKNOWN;
    }
    int32_t rc = geniex_init();
    if (rc != GENIEX_SUCCESS) return rc;

    geniex_LlmCreateInput input = {0};
    input.model_path = path;
    input.plugin_id = "llama_cpp";
    input.device_id = "HTP0";
    input.config.n_ctx = 32768;
    input.config.n_batch = 2048;
    input.config.n_ubatch = 128;
    input.config.n_gpu_layers = -1;
    input.config.power_mode = GENIEX_POWER_MODE_BURST;
    rc = geniex_llm_create(&input, handle);
    if (rc != GENIEX_SUCCESS) geniex_deinit();
    return rc;
}
```

Change `MM_SELECT` to `2` and `MM_FWHT` to `0` for FP16 matmul, or leave `MM_SELECT=3` and set `MM_FWHT=0` for W8A8 without rotation. Set the library/plugin paths as in the benchmark recipe. After generation, free returned text with `geniex_free()`, destroy the model, and call `geniex_deinit()` when the application shuts down.

The same initialization rule applies to direct llama.cpp C API users: set the environment before backend registration, put the registered `HTP0` device in a null-terminated `llama_model_params.devices` array, set `n_gpu_layers=-1`, and set context `n_ctx=32768`, `n_batch=2048`, `n_ubatch` to the validated value, `flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED`, and `type_k=type_v=GGML_TYPE_F16`.
