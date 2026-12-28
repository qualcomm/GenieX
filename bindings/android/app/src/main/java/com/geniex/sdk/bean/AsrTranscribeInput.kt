// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package com.geniex.sdk.bean

data class AsrTranscribeInput(
    /** WAV, MP3 or FLAC file */
    val audioPath: String,
    /** ISO 639-1 code; `null` or "auto" detects */
    val language: String? = null,
    /** "none" (default), "segment" or "word" */
    val timestamps: String? = null,
    /** 0 = plugin default, 1 = greedy */
    val beamSize: Int = 0,
)
