// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package main

import "testing"

func TestHexagonRootFlags(t *testing.T) {
	oldMM, oldFWHT, oldFA := hexMMSelect, hexMMFWHT, hexFASelect
	t.Cleanup(func() { hexMMSelect, hexMMFWHT, hexFASelect = oldMM, oldFWHT, oldFA })

	cmd := RootCmd()
	if err := cmd.ParseFlags([]string{"--hex-mm-select", "3", "--hex-mm-fwht", "1", "--hex-fa-select", "2"}); err != nil {
		t.Fatal(err)
	}
	if hexMMSelect != 3 || hexMMFWHT != 1 || hexFASelect != 2 {
		t.Fatalf("Hexagon flags parsed as mm=%d fwht=%d fa=%d", hexMMSelect, hexMMFWHT, hexFASelect)
	}
}
