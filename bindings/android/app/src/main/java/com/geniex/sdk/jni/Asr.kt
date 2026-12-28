// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package com.geniex.sdk.jni

import com.geniex.sdk.bean.AsrCreateInput
import com.geniex.sdk.bean.AsrTranscribeInput
import com.geniex.sdk.bean.AsrTranscribeResult

internal class Asr {
    external fun create(asrCreateInput: AsrCreateInput): Long

    external fun destroy(handle: Long): Int

    external fun transcribe(handle: Long, input: AsrTranscribeInput): AsrTranscribeResult

    external fun listSupportedLanguages(handle: Long): Array<String>
}
