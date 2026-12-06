// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package middleware

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
)

func serveWith(handler gin.HandlerFunc) {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(GIL)
	r.GET("/", handler)
	r.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/", nil))
}

// A handler that registers a release hook has it run when the request releases
// the GIL — the keep-alive cache uses this to stamp its idle timer at request
// end, measuring idle from when generation finished (#1322).
func TestGILRunsReleaseHook(t *testing.T) {
	ran := false
	serveWith(func(*gin.Context) { RunOnRelease(func() { ran = true }) })

	if !ran {
		t.Fatal("release hook did not run")
	}
}

// A request that registers no hook clears the previous request's hook, so
// management endpoints like /api/model don't run a stale release action.
func TestGILClearsHookBetweenRequests(t *testing.T) {
	serveWith(func(*gin.Context) { RunOnRelease(func() {}) })
	serveWith(func(*gin.Context) {})

	if pendingRelease != nil {
		t.Fatal("pendingRelease not cleared after a request without a hook")
	}
}

// A request whose client disconnects while it waits for the GIL is dropped
// instead of running its handler once the lock frees up.
func TestGILSkipsRequestCancelledWhileQueued(t *testing.T) {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(GIL)
	ran := false
	r.GET("/", func(*gin.Context) { ran = true })

	GILock.Lock() // another request is in flight
	defer GILock.Unlock()
	ctx, cancel := context.WithCancel(context.Background())
	rec := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil).WithContext(ctx))
		close(done)
	}()

	cancel() // client gives up while queued
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("queued request kept waiting after its client disconnected")
	}
	if ran {
		t.Fatal("handler ran for a request cancelled while queued")
	}
	if rec.Code != statusClientClosedRequest {
		t.Fatalf("status = %d, want %d", rec.Code, statusClientClosedRequest)
	}
}

// The lock a cancelled waiter was racing for must be released, not leaked, so
// later requests still run.
func TestGILCancelledWaiterDoesNotLeakLock(t *testing.T) {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(GIL)
	r.GET("/", func(*gin.Context) {})

	GILock.Lock()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		r.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/", nil).WithContext(ctx))
		close(done)
	}()
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		GILock.Unlock()
		t.Fatal("queued request kept waiting after its client disconnected")
	}
	GILock.Unlock()

	deadline := time.Now().Add(2 * time.Second)
	for !GILock.TryLock() {
		if time.Now().After(deadline) {
			t.Fatal("GIL still held after the cancelled waiter should have released it")
		}
		time.Sleep(5 * time.Millisecond)
	}
	GILock.Unlock()
}
