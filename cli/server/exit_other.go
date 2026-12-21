// Copyright 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

//go:build !windows

package server

import "os"

// exitNow ends the process at once. On POSIX, os.Exit is exit_group: no C
// destructors or atexit handlers run, so nothing can call back into Go.
func exitNow(code int) {
	os.Exit(code)
}
