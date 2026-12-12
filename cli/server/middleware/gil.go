// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package middleware

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"

	"github.com/gin-gonic/gin"
)

// GILock serializes all API requests. The keep-alive sweeper shares it so a
// model is only freed while no request is in flight, never mid-generation
// (#1322).
var GILock = newRequestLock()

// requestLock supports cancellation while waiting without leaving a goroutine
// blocked behind a long-running request.
type requestLock struct {
	token chan struct{}
}

func newRequestLock() *requestLock {
	l := &requestLock{token: make(chan struct{}, 1)}
	l.token <- struct{}{}
	return l
}

func (l *requestLock) Lock() { <-l.token }

func (l *requestLock) TryLock() bool {
	select {
	case <-l.token:
		return true
	default:
		return false
	}
}

func (l *requestLock) Unlock() { l.token <- struct{}{} }

func (l *requestLock) lockContext(ctx context.Context) bool {
	select {
	case <-l.token:
		return true
	case <-ctx.Done():
		return false
	}
}

// pendingRelease runs when the request releases the GIL; guarded by GILock,
// reset per request. See RunOnRelease.
var pendingRelease func()

// statusClientClosedRequest is nginx's non-standard 499, used for a request
// dropped from the queue because its client disconnected.
const statusClientClosedRequest = 499

// Buffer request bodies before queuing so net/http can detect disconnects.
// The limit also bounds the memory consumed by each queued request.
const maxQueuedBodyBytes = 64 << 20

func GIL(c *gin.Context) {
	if c.Request.Body != nil && c.Request.Body != http.NoBody {
		body, err := io.ReadAll(http.MaxBytesReader(c.Writer, c.Request.Body, maxQueuedBodyBytes))
		if err != nil {
			var tooLarge *http.MaxBytesError
			if errors.As(err, &tooLarge) {
				c.AbortWithStatus(http.StatusRequestEntityTooLarge)
			} else {
				c.AbortWithStatus(http.StatusBadRequest)
			}
			return
		}
		c.Request.Body = io.NopCloser(bytes.NewReader(body))
	}
	// Block rather than fail so briefly queued requests don't 429, but stop
	// waiting once the client is gone: otherwise an abandoned request (e.g. an
	// opencode retry after a timeout) still runs a full model load or
	// generation when its turn comes, and keeps everything behind it waiting.
	ctx := c.Request.Context()
	if !GILock.lockContext(ctx) {
		c.AbortWithStatus(statusClientClosedRequest)
		return
	}
	if ctx.Err() != nil {
		// Disconnected between acquiring the lock and now.
		GILock.Unlock()
		c.AbortWithStatus(statusClientClosedRequest)
		return
	}
	pendingRelease = nil
	defer func() {
		if pendingRelease != nil {
			pendingRelease()
		}
		GILock.Unlock()
	}()

	c.Next()
}

// RunOnRelease schedules f to run when the current request releases the GIL.
// Caller holds GILock (i.e. runs inside a request handler).
func RunOnRelease(f func()) {
	pendingRelease = f
}
