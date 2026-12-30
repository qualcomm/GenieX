// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package utils

// llama3ToolCall is a JSON call after the marker Llama 3 may put in front of it:
//
//	<|python_tag|>{"name": "get_weather", "parameters": {"city": "Beijing"}}
type llama3ToolCall struct {
	begin markerScan
}

func newLlama3ToolCall() *llama3ToolCall {
	return &llama3ToolCall{begin: markerScan{marker: "<|python_tag|>"}}
}

func (t *llama3ToolCall) parse(s string) []toolCallFn { return parseJSONToolCalls(s) }

func (t *llama3ToolCall) feed(all string, from int) (int, int) {
	if from > t.begin.start {
		t.begin.reset(from)
	}
	t.begin.feed(all)
	if t.begin.done == 0 {
		if t.begin.start < len(all) {
			return t.begin.start, -1
		}
		return -1, -1
	}
	body := skipSpace(all, t.begin.done)
	if body == len(all) {
		return t.begin.start, -1
	}
	if all[body] != '{' {
		return t.begin.start, t.begin.done // built-in tools write code here, not JSON
	}
	var walk braceWalk
	n := walk.feed(all[body:])
	if n < 0 {
		return t.begin.start, -1
	}
	return t.begin.start, body + n
}
