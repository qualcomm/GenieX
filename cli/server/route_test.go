// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/qualcomm/GenieX/cli/server/middleware"
)

// Regression test for #1649: the model endpoints must answer while another
// request holds the GIL, and generation must still wait for it.
func TestModelRoutesDoNotWaitForGIL(t *testing.T) {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	RegisterAPIv1(r)

	middleware.GILock.Lock()
	defer middleware.GILock.Unlock()

	tests := []struct {
		name, method, path string
		wantWait           bool
	}{
		{"list", http.MethodGet, "/v1/models", false},
		{"retrieve", http.MethodGet, "/v1/models/org/repo:Q4_0", false},
		{"chat", http.MethodPost, "/v1/chat/completions", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// A request queued on the GIL returns 499 once its context ends.
			ctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			w := httptest.NewRecorder()
			r.ServeHTTP(w, httptest.NewRequest(tt.method, tt.path, strings.NewReader("{}")).WithContext(ctx))
			if waited := w.Code == 499; waited != tt.wantWait {
				t.Errorf("%s %s: waited for the GIL = %v (status %d), want %v", tt.method, tt.path, waited, w.Code, tt.wantWait)
			}
		})
	}
}
