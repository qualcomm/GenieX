// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package middleware

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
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

type failedBody struct{}

func (failedBody) Read([]byte) (int, error) { return 0, errors.New("interrupted upload") }
func (failedBody) Close() error             { return nil }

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

func TestGILPreservesQueuedPostBody(t *testing.T) {
	gin.SetMode(gin.TestMode)
	bodyRead := make(chan struct{})
	r := gin.New()
	r.Use(func(c *gin.Context) {
		c.Request.Body = &observedBody{ReadCloser: c.Request.Body, read: bodyRead}
		c.Next()
	}, GIL)
	r.POST("/", func(c *gin.Context) {
		body, err := io.ReadAll(c.Request.Body)
		if err != nil {
			c.Status(http.StatusBadRequest)
			return
		}
		c.String(http.StatusOK, "%s", body)
	})
	s := httptest.NewServer(r)
	defer s.Close()

	GILock.Lock()
	locked := true
	defer func() {
		if locked {
			GILock.Unlock()
		}
	}()
	const body = `{"message":"hello"}`
	result := make(chan string, 1)
	go func() {
		resp, err := http.Post(s.URL, "application/json", strings.NewReader(body))
		if err != nil {
			result <- err.Error()
			return
		}
		defer resp.Body.Close()
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			result <- err.Error()
			return
		}
		result <- fmt.Sprintf("%d %s", resp.StatusCode, data)
	}()
	awaitSignal(t, bodyRead, "request body was not read")
	GILock.Unlock()
	locked = false
	select {
	case got := <-result:
		if want := "200 " + body; got != want {
			t.Fatalf("response = %q, want %q", got, want)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("queued request did not complete")
	}
}

func TestGILRejectsFailedBodyRead(t *testing.T) {
	gin.SetMode(gin.TestMode)
	ran := false
	r := gin.New()
	r.Use(GIL)
	r.POST("/", func(*gin.Context) { ran = true })
	req := httptest.NewRequest(http.MethodPost, "/", nil)
	req.Body = failedBody{}
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if ran || rec.Code != http.StatusBadRequest {
		t.Fatalf("handler ran = %v, status = %d; want false, 400", ran, rec.Code)
	}
}
