// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/bytedance/sonic"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/ssestream"
	"github.com/spf13/cobra"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
	"github.com/qualcomm/GenieX/cli/cmd/geniex/common"
	"github.com/qualcomm/GenieX/cli/internal/config"
	"github.com/qualcomm/GenieX/cli/internal/render"
)

func tagServerError(err error, response *http.Response) error {
	var ne *net.OpError
	if errors.As(err, &ne) {
		return fmt.Errorf("%w: %v", common.ErrServerUnreachable, err)
	}
	var apiErr *openai.Error
	if errors.As(err, &apiErr) && apiErr.Message != "" {
		return fmt.Errorf("%w: %s", err, apiErr.Message)
	}
	// Older and current GenieX servers also send a flat {"error":"...","code":...}
	// body. openai-go preserves the response body even when decoding it fails.
	var typeErr *json.UnmarshalTypeError
	if response != nil && response.StatusCode >= http.StatusBadRequest && errors.As(err, &typeErr) {
		defer response.Body.Close()
		var body struct {
			Message string `json:"error"`
			Code    *int32 `json:"code"`
		}
		if json.NewDecoder(response.Body).Decode(&body) == nil && body.Message != "" {
			if body.Code != nil {
				return fmt.Errorf("server returned HTTP %d: %s (code %d)", response.StatusCode, body.Message, *body.Code)
			}
			return fmt.Errorf("server returned HTTP %d: %s", response.StatusCode, body.Message)
		}
	}
	return err
}

// tagStreamError recovers the source SDKError from the `code` extension the
// server attaches to an SSE error event, so Processor can react to e.g.
// ErrLlmTokenizationContextLength. Transport errors fall back to tagServerError.
func tagStreamError(err error, response *http.Response) error {
	var se *ssestream.StreamError
	if errors.As(err, &se) {
		var body struct {
			Code *int32 `json:"code"`
		}
		// code < 0 means the server error was not an SDKError (SDKErrorCode
		// returns -1); keep the original stream error in that case.
		if sonic.Unmarshal(se.Event.Data, &body) == nil && body.Code != nil && *body.Code >= 0 {
			return geniex_sdk.SDKError(*body.Code)
		}
	}
	return tagServerError(err, response)
}

var client openai.Client

func run() *cobra.Command {
	runCmd := &cobra.Command{
		GroupID: "inference",
		Use:     "run <model-name>[:<precision>]",
		Short:   "Infer a model with server",
		Long:    "Infer a model with server. The server must be running and the model should be downloaded and cached locally. Append ':<precision>' to pick a specific precision.",
	}

	runCmd.Args = cobra.MatchAll(cobra.ExactArgs(1), cobra.OnlyValidArgs)
	for _, flags := range flagGroups {
		runCmd.Flags().AddFlagSet(flags)
	}

	runCmd.SetUsageFunc(flagGroupedUsage)

	runCmd.RunE = func(cmd *cobra.Command, args []string) error {
		name, quant := geniex_sdk.SplitNamePrecision(args[0])
		fullName := geniex_sdk.JoinNamePrecision(name, quant)

		client = openai.NewClient(
			option.WithBaseURL(fmt.Sprintf("http://%s/v1", config.Get().Host)),
			// option.WithRequestTimeout(time.Second*15),
		)

		ctx := cmd.Context()
		// Doubles as the reachability probe. Only the server knows a remote model's type.
		var model struct {
			ModelType string `json:"model_type"`
		}
		var response *http.Response
		if err := client.Get(ctx, "models/"+fullName, nil, &model, option.WithResponseInto(&response)); err != nil {
			return tagServerError(err, response)
		}
		modelType, ok := geniex_sdk.ParseModelType(model.ModelType)
		if !ok {
			return fmt.Errorf("server reported an unsupported model type %q for %s", model.ModelType, fullName)
		}

		if modelType == geniex_sdk.ModelTypeASR {
			return runTranscriptions(ctx, fullName)
		}
		return runCompletions(ctx, fullName, modelType)
	}
	return runCmd
}

func grammarForRun(path, inline string) (string, error) {
	if inline != "" || path == "" {
		return inline, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("read grammar file %q: %w", path, err)
	}
	return string(data), nil
}

func runCompletions(ctx context.Context, name string, modelType geniex_sdk.ModelType) error {
	grammar, err := grammarForRun(grammarPath, grammarString)
	if err != nil {
		return err
	}
	var samplerOptions []option.RequestOption
	for _, f := range samplerFlagFields {
		if samplerFlags.Changed(f.name) {
			samplerOptions = append(samplerOptions, option.WithJSONSet(strings.ReplaceAll(f.name, "-", "_"), f.value))
		}
	}

	// warm up
	spin := render.NewSpinner("loading model...")
	spin.Start()
	warmUpRequest := openai.ChatCompletionNewParams{
		Messages: nil,
		Model:    name,
	}
	if systemPrompt != "" {
		warmUpRequest.Messages = append(warmUpRequest.Messages, openai.SystemMessage(systemPrompt))
	}
	var response *http.Response
	_, err = client.Chat.Completions.New(ctx,
		warmUpRequest,
		option.WithResponseInto(&response),
		option.WithJSONSet("ngl", ngl),
		option.WithJSONSet("nctx", nctx),
		option.WithJSONSet("compute", computeUnit),
		option.WithJSONSet("vit_compute", vitComputeUnit),
		option.WithJSONSet("spec_type", specType),
		option.WithJSONSet("spec_draft_model", draftModel),
		option.WithJSONSet("spec_n_max", draftTokens),
		option.WithJSONSet("spec_n_min", draftMin),
		option.WithJSONSet("spec_p_min", draftPMin),
		option.WithJSONSet("power_mode", powerMode),
		option.WithJSONSet("reasoning_format", "none"),
	)
	spin.Stop()

	if err != nil {
		return tagServerError(err, response)
	}

	// repl
	var history []openai.ChatCompletionMessageParamUnion
	if systemPrompt != "" {
		history = append(history, openai.SystemMessage(systemPrompt))
	}

	processor := &common.Processor{
		ParseFile: modelType == geniex_sdk.ModelTypeVLM,
		Verbose:   verbose,
		TestMode:  testMode,
		Reset: func() error {
			history = nil
			var response *http.Response
			_, err := client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
				Messages: nil,
				Model:    name,
			}, option.WithResponseInto(&response))
			return tagServerError(err, response)
		},
		Run: func(prompt string, images, audios []string, onToken func(string) bool) (string, geniex_sdk.ProfileData, error) {
			if len(images) > 0 || len(audios) > 0 {
				contents := make([]openai.ChatCompletionContentPartUnionParam, 0)
				contents = append(contents, openai.ChatCompletionContentPartUnionParam{
					OfText: &openai.ChatCompletionContentPartTextParam{
						Text: prompt,
					},
				})
				for _, image := range images {
					contents = append(contents, openai.ChatCompletionContentPartUnionParam{
						OfImageURL: &openai.ChatCompletionContentPartImageParam{
							ImageURL: openai.ChatCompletionContentPartImageImageURLParam{
								URL: image,
							},
						},
					})
				}
				for _, audio := range audios {
					contents = append(contents, openai.ChatCompletionContentPartUnionParam{
						OfInputAudio: &openai.ChatCompletionContentPartInputAudioParam{
							InputAudio: openai.ChatCompletionContentPartInputAudioInputAudioParam{
								Data: audio,
							},
						},
					})
				}
				history = append(history, openai.UserMessage(contents))
			} else {
				history = append(history, openai.UserMessage(prompt))
			}

			start := time.Now()
			acc := openai.ChatCompletionAccumulator{}
			var response *http.Response
			stream := client.Chat.Completions.NewStreaming(ctx, openai.ChatCompletionNewParams{
				Messages:            history,
				Model:               name,
				StreamOptions:       openai.ChatCompletionStreamOptionsParam{IncludeUsage: openai.Opt(true)},
				MaxCompletionTokens: openai.Int(int64(maxTokens)),
			}, append(samplerOptions,
				option.WithResponseInto(&response),
				option.WithJSONSet("enable_think", enableThink),
				option.WithJSONSet("grammar_string", grammar),
				option.WithJSONSet("ngl", ngl),
				option.WithJSONSet("nctx", nctx),
				option.WithJSONSet("compute", computeUnit),
				option.WithJSONSet("vit_compute", vitComputeUnit),
				option.WithJSONSet("spec_type", specType),
				option.WithJSONSet("spec_draft_model", draftModel),
				option.WithJSONSet("spec_n_max", draftTokens),
				option.WithJSONSet("spec_n_min", draftMin),
				option.WithJSONSet("spec_p_min", draftPMin),
				option.WithJSONSet("power_mode", powerMode),
				option.WithJSONSet("reasoning_format", "none"),
			)...)

			var firstToken time.Time
			var profileData geniex_sdk.ProfileData
			for stream.Next() {
				if firstToken.IsZero() {
					firstToken = time.Now()
				}

				chunk := stream.Current()
				acc.AddChunk(chunk)
				if len(chunk.Choices) > 0 {
					if !onToken(chunk.Choices[0].Delta.Content) {
						stream.Close()
						break
					}
				}
				if chunk.Usage.PromptTokens > 0 {
					profileData.TotalPromptTokens = chunk.Usage.PromptTokens
					profileData.PromptTokens = chunk.Usage.PromptTokens - chunk.Usage.PromptTokensDetails.CachedTokens
					profileData.GeneratedTokens = chunk.Usage.CompletionTokens
					det := chunk.Usage.CompletionTokensDetails
					profileData.DraftNAccepted = det.AcceptedPredictionTokens
					profileData.DraftNTotal = det.AcceptedPredictionTokens + det.RejectedPredictionTokens
				}
			}

			// zero token generated
			if firstToken.IsZero() {
				firstToken = time.Now()
			}

			end := time.Now()
			profileData.TTFT = firstToken.Sub(start).Microseconds()
			profileData.PromptTime = profileData.TTFT
			profileData.DecodeTime = end.Sub(firstToken).Microseconds()
			profileData.DecodingSpeed = float64(profileData.GeneratedTokens) / float64(end.Sub(firstToken).Seconds())

			if stream.Err() != nil {
				return "", profileData, tagStreamError(stream.Err(), response)
			}

			if len(acc.Choices) > 0 {
				history = append(history, openai.AssistantMessage(acc.Choices[0].Message.Content))
				return acc.Choices[0].Message.Content, profileData, nil
			}

			return "", profileData, nil
		},
	}
	if len(prompt) > 0 || input != "" {
		processor.GetPrompt = getPromptOrInput
	} else {
		repl := common.Repl{}
		repl.Reset = processor.Reset
		defer repl.Close()
		processor.GetPrompt = repl.GetPrompt
	}
	return processor.Process()
}

type transcriptionResponse struct {
	Text     string `json:"text"`
	Segments []struct {
		Start float32 `json:"start"`
		End   float32 `json:"end"`
		Text  string  `json:"text"`
	} `json:"segments"`
	Words []struct {
		Word  string  `json:"word"`
		Start float32 `json:"start"`
		End   float32 `json:"end"`
	} `json:"words"`
}

func postTranscription(ctx context.Context, name, audio string) (*transcriptionResponse, error) {
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	fields := map[string]string{
		"model":      name,
		"language":   asrLanguage,
		"compute":    computeUnit,
		"power_mode": powerMode,
		"beam_size":  strconv.Itoa(int(asrBeamSize)),
	}
	if asrTimestamps != "none" {
		fields["response_format"] = "verbose_json"
		if asrTimestamps == "word" {
			fields["timestamp_granularities[]"] = "word"
		}
	}
	for k, v := range fields {
		if v != "" {
			if err := w.WriteField(k, v); err != nil {
				return nil, err
			}
		}
	}
	if audio != "" {
		f, err := os.Open(audio)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		part, err := w.CreateFormFile("file", filepath.Base(audio))
		if err != nil {
			return nil, err
		}
		if _, err := io.Copy(part, f); err != nil {
			return nil, err
		}
	}
	if err := w.Close(); err != nil {
		return nil, err
	}

	var res transcriptionResponse
	var response *http.Response
	err := client.Post(ctx, "audio/transcriptions", nil, &res,
		option.WithRequestBody(w.FormDataContentType(), body.Bytes()),
		option.WithResponseInto(&response))
	if err != nil {
		return nil, tagServerError(err, response)
	}
	return &res, nil
}

func runTranscriptions(ctx context.Context, name string) error {
	spin := render.NewSpinner("loading model...")
	spin.Start()
	_, err := postTranscription(ctx, name, "")
	spin.Stop()
	if err != nil {
		return err
	}

	processor := &common.Processor{
		Verbose:  verbose,
		TestMode: testMode,
		Run: func(line string, _, _ []string, onToken func(string) bool) (string, geniex_sdk.ProfileData, error) {
			audio := strings.Trim(strings.TrimSpace(line), `"'`)
			if audio == "" {
				return "", geniex_sdk.ProfileData{}, common.ErrNoAudio
			}
			res, err := postTranscription(ctx, name, audio)
			if err != nil {
				return "", geniex_sdk.ProfileData{}, err
			}
			for _, s := range res.Segments {
				onToken(fmt.Sprintf("[%7.2f -> %7.2f] %s\n", s.Start, s.End, strings.TrimSpace(s.Text)))
			}
			for _, wd := range res.Words {
				onToken(fmt.Sprintf("[%7.2f -> %7.2f] %s\n", wd.Start, wd.End, wd.Word))
			}
			if len(res.Segments) == 0 && len(res.Words) == 0 {
				onToken(res.Text)
			}
			return res.Text, geniex_sdk.ProfileData{}, nil
		},
	}
	getPrompt, closeRepl := audioPrompter()
	defer closeRepl()
	processor.GetPrompt = getPrompt
	return processor.Process()
}
