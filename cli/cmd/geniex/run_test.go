// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/spf13/viper"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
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

// A prompt that overflows the context resets the chat and carries on (#1498).
func TestRunResetsOnContextOverflow(t *testing.T) {
	resetServeTestViper(t)
	viper.SetDefault("host", "")
	previousClient, previousSystem, previousPrompt, previousNCtx := client, systemPrompt, prompt, nctx
	t.Cleanup(func() {
		client, systemPrompt, prompt, nctx = previousClient, previousSystem, previousPrompt, previousNCtx
	})

	var got []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"model_type":"llm"}`)
			return
		}
		var body struct {
			NCtx     int32
			Stream   bool
			Messages []struct{ Content string }
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		contents := []string{}
		for _, m := range body.Messages {
			contents = append(contents, m.Content)
		}
		got = append(got, fmt.Sprintf("%d %s", body.NCtx, strings.Join(contents, ",")))
		if !body.Stream {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, "null")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if contents[len(contents)-1] == "long" {
			fmt.Fprintf(w, "data: {\"error\":\"too long\",\"code\":%d}\n\n", geniex_sdk.SDKErrorCode(geniex_sdk.ErrLlmGenerationPromptTooLong))
			return
		}
		io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()
	t.Setenv("GENIEX_HOST", strings.TrimPrefix(server.URL, "http://"))

	cmd := run()
	cmd.SetArgs([]string{"org/model", "--nctx", "512", "-s", "sys", "-p", "hi", "-p", "long", "-p", "again"})
	cmd.SilenceUsage, cmd.SilenceErrors = true, true
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	want := []string{"512 sys", "512 sys,hi", "512 sys,hi,ok,long", "512 sys", "512 sys,again"}
	if !slices.Equal(got, want) {
		t.Errorf("requests = %q, want %q", got, want)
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
