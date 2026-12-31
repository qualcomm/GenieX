// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package com.geniex.sdk.bean

/** One timestamped segment or word; times in seconds. */
data class AsrUnit(val text: String, val start: Float, val end: Float, val confidence: Float)

data class AsrTranscribeResult(
    val transcript: String,
    val units: Array<AsrUnit>,
    val profileData: ProfilingData,
)
