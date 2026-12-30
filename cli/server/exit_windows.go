// Copyright 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

//go:build windows

package server

import (
	"os"

	"golang.org/x/sys/windows"
)

// exitNow ends the process without running DLL detach code. os.Exit calls
// ExitProcess, which runs DLL_PROCESS_DETACH on this thread; a native library
// that logs there calls back into Go through the SDK log callback while the
// runtime is mid-exit, and Go aborts with "exitsyscall: syscall frame is no
// longer valid", leaving the process hung (#1736). TerminateProcess skips detach.
func exitNow(code int) {
	_ = windows.TerminateProcess(windows.CurrentProcess(), uint32(code))
	os.Exit(code) // not reached unless TerminateProcess failed
}
