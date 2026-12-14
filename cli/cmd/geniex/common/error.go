// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package common

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
	"github.com/qualcomm/GenieX/cli/internal/render"
)

// errorHints maps known sentinel errors to a multi-line hint shown in
// place of the raw error message. Keep the list short — only well-
// understood, user-actionable cases belong here.
const (
	hintParamNotSupported = `⚠️ The requested operation or parameter is not supported by the runtime.

👉 For decision-only models, use 'geniex decide' or /v1/decisions instead of text generation.
👉 On GPU/NPU, d1-2B and d1-omni read each question in one batch: retry long inputs with --compute cpu.
👉 For unsupported flags, run 'geniex infer -h' to see which are runtime-specific.`

	hintNotSupport = `⚠️ Oops. This model type is not supported yet.

👉 Try these:
- Check back later for updates.
- See help in our discord or slack.`

	hintModelLoad = `⚠️ Oops. Model failed to load.

👉 Try these:
- Redownload the model.
- Verify your system meets the model's requirements.
- Check your NPU / GPU driver version and update it if it's out of date.
- Re-run with '--log debug' (or higher) to see the underlying load failure.
- See help in our discord or slack.`

	hintPluginLoad = `⚠️ Oops. Runtime failed to load.

👉 Try these:
- Ensure all runtime dependencies are correct.
- See help in our discord or slack.`

	hintPluginInvalid = `⚠️ Oops. Runtime is invalid.

👉 Try these:
- This model may not be compatible with your system. Try another model.
- See help in our discord or slack.`

	hintPromptTooLong = `⚠️ Prompt too long — the input alone is longer than the context window.

👉 Try these:
- Shorten the prompt (or the conversation history) so it fits the window.
- llama_cpp: raise the window with '--nctx <N>' (default 4096), up to the model's trained max. Larger windows use more memory.
- qairt: the window is fixed at compile time and can't be raised at runtime. Add '--sliding-window' to evict the oldest context, or pull a bundle built for a longer context.`

	hintContextLength = `⚠️ Context length exceeded — the conversation outgrew the context window.

👉 Try these:
- llama_cpp: raise the window with '--nctx <N>' (default 4096), up to the model's trained max. Larger windows use more memory.
- qairt: the window is fixed at compile time and can't be raised at runtime. Add '--sliding-window' to keep chatting by evicting the oldest context, or pull a bundle built for a longer context.
- Or start a new conversation to clear the history.`

	hintHubUnreachable = `⚠️ Unable to reach the model hub while resolving metadata.

Possible causes: network timeout, corporate proxy, or firewall.

👉 Try these:
- Check that you can open huggingface.co (or aihub.qualcomm.com) in a browser.
- If you're behind a proxy, set HTTPS_PROXY before running geniex.
- Use a local model path if it's already downloaded.
- If the issue persists, see help in our discord or slack.`

	hintHubAuthRequired = `⚠️ The model hub rejected the request (auth required).

👉 Try these:
- For HuggingFace gated models, set HF_TOKEN to a token with access.
- Verify the token has not expired or been revoked.`

	hintModelNotFound = `⚠️ Model not found on the hub.

👉 Try these:
- Check the spelling of the model name.
- Run 'geniex model list' to see available AI Hub models.
- For HuggingFace models, pass the full repo path (e.g. unsloth/Qwen3-4B-GGUF).`

	hintRateLimited = `⚠️ The model hub is rate-limiting your requests.

👉 Try these:
- Wait a moment and run the command again.
- For HuggingFace gated models, set HF_TOKEN to raise your rate limit.`

	hintServerUnreachable = `⚠️ Could not reach the geniex server.

👉 Try these:
- Run 'geniex serve' in another terminal to start the server.
- If the server is on a different host or port, update 'host' via 'geniex config set host <addr>'.`

	hintPrecisionNotFound = `⚠️ The requested precision is not available locally.

👉 Try these:
- Run 'geniex list' to see what's been downloaded for this model.
- Run 'geniex pull <model>:<precision>' to download it.
- Drop the ':<precision>' suffix to be prompted from what's already downloaded.`

	hintCPUUnsupported = `⚠️ This device is missing CPU features that geniex requires, so it cannot run here.

👉 Try these:
- On a baseline ARMv8.0 board, install the CPU-only build instead: re-run the
  installer with '--cpu-only'.
- Otherwise run geniex on a newer device that meets the CPU requirements.
- If you believe this device should be supported, report it in our discord or slack with the output of 'uname -m' and 'cat /proc/cpuinfo'.`
)

// CLI-side sentinels. SDK sentinels live in bindings/go. Producers wrap with
// %w; PrintError matches via errors.Is.
var (
	// ErrServerUnreachable: dial failure against the geniex HTTP server
	// (geniex run path).
	ErrServerUnreachable = errors.New("server unreachable")
	// ErrPrecisionNotFound: the user-specified precision is missing from
	// the model's local manifest (or listed but not downloaded).
	ErrPrecisionNotFound = errors.New("precision not found")
	// ErrCPUUnsupported: geniex_init reported the CPU lacks a required
	// feature. The SDK returns the generic NOT_SUPPORTED code for this, so
	// callers wrap it here to get a CPU-specific hint distinct from the
	// unsupported-model-type case.
	ErrCPUUnsupported = errors.New("cpu feature unsupported")
)

var errorHints = []struct {
	sentinel error
	hint     string
	level    slog.Level
}{
	{geniex_sdk.ErrCommonParamNotSupported, hintParamNotSupported, slog.LevelWarn},
	{geniex_sdk.ErrCommonNotSupport, hintNotSupport, slog.LevelWarn},
	{geniex_sdk.ErrCommonModelLoad, hintModelLoad, slog.LevelError},
	{geniex_sdk.ErrCommonPluginLoad, hintPluginLoad, slog.LevelError},
	{geniex_sdk.ErrCommonPluginInvalid, hintPluginInvalid, slog.LevelError},
	{geniex_sdk.ErrLlmGenerationPromptTooLong, hintPromptTooLong, slog.LevelWarn},
	{geniex_sdk.ErrLlmTokenizationContextLength, hintContextLength, slog.LevelWarn},
	{geniex_sdk.ErrCommonAuth, hintHubAuthRequired, slog.LevelWarn},
	{geniex_sdk.ErrCommonHubModelNotFound, hintModelNotFound, slog.LevelWarn},
	{geniex_sdk.ErrCommonRateLimited, hintRateLimited, slog.LevelWarn},
	{geniex_sdk.ErrCommonHubServer, hintHubUnreachable, slog.LevelError},
	{geniex_sdk.ErrCommonNetwork, hintHubUnreachable, slog.LevelError},
	{ErrServerUnreachable, hintServerUnreachable, slog.LevelError},
	{ErrPrecisionNotFound, hintPrecisionNotFound, slog.LevelWarn},
	{ErrCPUUnsupported, hintCPUUnsupported, slog.LevelError},
}

// PrintError renders err for the user on stderr in the theme's error style.
// If err matches a known sentinel, the raw wrapped error is logged at the
// sentinel's level and the friendly hint is printed last; otherwise the raw
// error message is shown.
func PrintError(err error) {
	if err == nil {
		return
	}
	theme := render.GetTheme()
	for _, h := range errorHints {
		if errors.Is(err, h.sentinel) {
			slog.Log(context.Background(), h.level, "cli error", "err", err)
			fmt.Fprintln(os.Stderr, theme.Error.Sprint(h.hint))
			return
		}
	}
	fmt.Fprintln(os.Stderr, theme.Error.Sprintf("Error: %s", err))
}
