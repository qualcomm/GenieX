package com.geniex.sdk.bean

interface InputPluginBase {

    /**
     * [RuntimeIdValue] to use for the model.
     */
    val runtime_id: String?

    /**
     * Compute unit alias to use for this model. `null` / empty selects
     * [ComputeUnitValue.NPU] by default or [ComputeUnitValue.CPU] in a CPU-only
     * build. See [ComputeUnitValue] for the available aliases.
     */
    val compute_unit: String?
}

/**
 * User-facing compute unit aliases. The JNI layer (`jniutils::resolve_device`)
 * translates these to the concrete `compute_unit` and `n_gpu_layers` the
 * SDK runtimes consume. Mirrors `bindings/go/device.go` and
 * `bindings/python/geniex/auto.py`.
 *
 * - [CPU]    — no accelerator, forces `nGpuLayers = 0`.
 * - [GPU]    — Adreno via OpenCL (`llama_cpp`).
 * - [NPU]    — pins `llama_cpp` to one Hexagon NPU session (`HTP0`).
 * - [HYBRID] — automatically selects accelerators for `llama_cpp` and can
 *              split layers across the GPU and NPU. Resolves to [NPU] for
 *              `qairt`.
 */
enum class ComputeUnitValue(val value: String?) {
    /** Pure CPU inference. */
    CPU("cpu"),

    /** GPU (Adreno/OpenCL). */
    GPU("gpu"),

    /** Pinned Hexagon NPU session. */
    NPU("npu"),

    /** Automatic accelerator selection for `llama_cpp`. */
    HYBRID("hybrid")
}

enum class RuntimeIdValue(val value: String?) {
    LLAMA_CPP("llama_cpp"), QAIRT("qairt")
}
