// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package com.geniex.sdk

import com.geniex.sdk.bean.AsrCreateInput
import com.geniex.sdk.bean.AsrTranscribeInput
import com.geniex.sdk.bean.AsrTranscribeResult
import com.geniex.sdk.jni.Asr
import java.io.Closeable
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Wrapper class around the native ASR (speech-to-text) interface.
 *
 * Example:
 * ```
 * val asr = AsrWrapper.builder().asrCreateInput(AsrCreateInput(modelPath)).build().getOrThrow()
 * val text = asr.transcribe(AsrTranscribeInput("/sdcard/a.wav")).getOrThrow().transcript
 * ```
 */
class AsrWrapper private constructor(private val dispatcher: CoroutineDispatcher) : Closeable {

    private val asr = Asr()
    private var handle: Long = 0

    companion object {
        fun builder() = Builder()
    }

    class Builder {
        private var asrCreateInput: AsrCreateInput? = null
        private var dispatcher: CoroutineDispatcher = Dispatchers.IO

        /** Sets the ASR creation input (required). */
        fun asrCreateInput(asrCreateInput: AsrCreateInput) = apply { this.asrCreateInput = asrCreateInput }

        /** Sets the coroutine dispatcher (default = [Dispatchers.IO]). */
        fun dispatcher(dispatcher: CoroutineDispatcher) = apply { this.dispatcher = dispatcher }

        suspend fun build(): Result<AsrWrapper> =
                withContext(dispatcher) {
                    runCatching {
                        val input = asrCreateInput ?: throw IllegalArgumentException("modelPath required")
                        val wrapper = AsrWrapper(dispatcher)
                        wrapper.handle = wrapper.asr.create(input)
                        wrapper
                    }
                }
    }

    suspend fun transcribe(input: AsrTranscribeInput): Result<AsrTranscribeResult> =
            withContext(dispatcher) { runCatching { asr.transcribe(handle, input) } }

    suspend fun supportedLanguages(): Result<List<String>> =
            withContext(dispatcher) { runCatching { asr.listSupportedLanguages(handle).toList() } }

    override fun close() {
        destroy()
    }

    fun destroy(): Int {
        var result = 0
        if (handle != 0L) {
            result = asr.destroy(handle)
            handle = 0L
        }
        return result
    }
}
