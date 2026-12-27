// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package utils

import "testing"

func TestLlama3ToolCall(t *testing.T) {
	const call = `{"name": "get_weather", "parameters": {"city": "Beijing"}}`
	want := []toolCallFn{{Name: "get_weather", Arguments: `{"city": "Beijing"}`}}
	checkToolCallScanner(t, `<|python_tag|>`+call, "", want, nil)
	// Built-in tools write code after the marker: not a JSON call, so it stays text.
	checkToolCallScanner(t, `<|python_tag|>print(1)`, `<|python_tag|>print(1)`, nil, nil)
}
