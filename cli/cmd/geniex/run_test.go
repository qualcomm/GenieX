// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/viper"
)

func TestRunReportsServerError(t *testing.T) {
	resetServeTestViper(t)
	viper.SetDefault("host", "")
	previousClient := client
	t.Cleanup(func() { client = previousClient })
	for _, tt := range []struct {
		name, body, want string
	}{
		{"GenieX error", `{"code":-100201,"error":"SDKError(Model loading failed)"}`, "server returned HTTP 500: SDKError(Model loading failed) (code -100201)"},
		{"OpenAI error", `{"error":{"message":"model is unavailable","type":"server_error"}}`, "model is unavailable"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				switch r.Method + " " + r.URL.Path {
				case "GET /v1/models/qualcomm/Qwen3-VL-4B-Instruct":
					io.WriteString(w, `{"model_type":"vlm"}`)
				case "POST /v1/chat/completions":
					w.Header().Set("x-should-retry", "false")
					w.WriteHeader(http.StatusInternalServerError)
					io.WriteString(w, tt.body)
				default:
					t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer server.Close()
			t.Setenv("GENIEX_HOST", strings.TrimPrefix(server.URL, "http://"))
			cmd := run()
			cmd.SetArgs([]string{"qualcomm/Qwen3-VL-4B-Instruct"})
			cmd.SilenceUsage, cmd.SilenceErrors = true, true
			if err := cmd.Execute(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("run returned %v, want server message %q", err, tt.want)
			}
		})
	}
}

func TestGrammarForRun(t *testing.T) {
	const grammar = `root ::= "YES"`
	dir := t.TempDir()
	path := filepath.Join(dir, "grammar.gbnf")
	missing := filepath.Join(dir, "missing.gbnf")
	if err := os.WriteFile(path, []byte(grammar), 0600); err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		name, path, inline, want string
		wantErr                  bool
	}{
		{name: "no grammar"},
		{name: "inline grammar", inline: grammar, want: grammar},
		{name: "local file", path: path, want: grammar},
		{name: "inline overrides file", path: missing, inline: grammar, want: grammar},
		{name: "missing file", path: missing, wantErr: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := grammarForRun(tt.path, tt.inline)
			if (err != nil) != tt.wantErr || got != tt.want {
				t.Errorf("grammarForRun(%q, %q) = (%q, %v), want (%q, error=%v)",
					tt.path, tt.inline, got, err, tt.want, tt.wantErr)
			}
		})
	}
}

func TestRunSendsStopSequences(t *testing.T) {
	resetServeTestViper(t)
	viper.SetDefault("host", "")
	previousClient, previousPrompt, previousStop := client, prompt, stop
	t.Cleanup(func() { client, prompt, stop = previousClient, previousPrompt, previousStop })

	var last string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		last = string(body)
		if strings.Contains(last, `"stream":true`) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model_type":"llm"}`)
	}))
	defer server.Close()
	t.Setenv("GENIEX_HOST", strings.TrimPrefix(server.URL, "http://"))

	cmd := run()
	cmd.SetArgs([]string{"org/model", "--stop", "END", "-p", "hi"})
	cmd.SilenceUsage, cmd.SilenceErrors = true, true
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	if want := `"stop":["END"]`; !strings.Contains(last, want) {
		t.Errorf("request = %s, want it to contain %s", last, want)
	}
}
