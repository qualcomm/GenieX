// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package com.geniex.sdk.bean

data class AsrCreateInput(
    override val model_path: String,
    override val config: ModelConfig = ModelConfig(),
    /**
     * [RuntimeIdValue] to use for the model; ASR runs on `llama_cpp`
     */
    override val runtime_id: String? = "llama_cpp",
    /**
     * Compute unit alias. `null` selects the first NPU, falling back to CPU.
     */
    override val compute_unit: String? = null,
) : CreateInputBase
