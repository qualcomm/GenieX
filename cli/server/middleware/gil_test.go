// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package middleware

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
)

type observedBody struct {
	io.ReadCloser
	read chan struct{}
}

func (b *observedBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err == io.EOF {
		select {
		case <-b.read:
		default:
			close(b.read)
		}
	}
	return n, err
}

func awaitSignal(t *testing.T, ch <-chan struct{}, message string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(3 * time.Second):
		t.Fatal(message)
	}
}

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

func TestGILSkipsDisconnectedPost(t *testing.T) {
	gin.SetMode(gin.TestMode)
	bodyRead := make(chan struct{})
	disconnected := make(chan struct{})
	finished := make(chan struct{})
	ran := make(chan struct{}, 1)
	r := gin.New()
	r.Use(func(c *gin.Context) {
		c.Request.Body = &observedBody{ReadCloser: c.Request.Body, read: bodyRead}
		context.AfterFunc(c.Request.Context(), func() { close(disconnected) })
		defer close(finished)
		c.Next()
	}, GIL)
	r.POST("/", func(*gin.Context) { ran <- struct{}{} })
	s := httptest.NewServer(r)
	defer s.Close()

	GILock.Lock()
	locked := true
	defer func() {
		if locked {
			GILock.Unlock()
		}
	}()
	conn, err := net.Dial("tcp", s.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	body := `{"message":"hello"}`
	if _, err := fmt.Fprintf(conn, "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%s", len(body), body); err != nil {
		t.Fatal(err)
	}
	awaitSignal(t, bodyRead, "request body was not read")
	conn.Close()
	awaitSignal(t, disconnected, "disconnect was not detected while queued")
	awaitSignal(t, finished, "cancelled request did not leave the queue")
	GILock.Unlock()
	locked = false
	select {
	case <-ran:
		t.Fatal("handler ran after client disconnected")
	default:
	}
}
