// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package handler

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
	"github.com/qualcomm/GenieX/cli/server/service"
	"github.com/qualcomm/GenieX/cli/server/types"
)

type transcriptionSegment struct {
	ID    int     `json:"id"`
	Start float32 `json:"start"`
	End   float32 `json:"end"`
	Text  string  `json:"text"`
}

type transcriptionWord struct {
	Word  string  `json:"word"`
	Start float32 `json:"start"`
	End   float32 `json:"end"`
}

// Transcriptions implements OpenAI's multipart /v1/audio/transcriptions. Extra
// form fields compute, power_mode and beam_size pick how the model is run.
func Transcriptions(c *gin.Context) {
	model := c.PostForm("model")
	format := c.DefaultPostForm("response_format", "json")
	if !slices.Contains([]string{"json", "text", "verbose_json"}, format) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "response_format must be json, text or verbose_json"})
		return
	}
	if c.PostForm("stream") == "true" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "streaming is not supported"})
		return
	}

	paths, err := geniex_sdk.ModelGetPaths(model)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if paths.ModelType != geniex_sdk.ModelTypeASR {
		c.JSON(http.StatusBadRequest, gin.H{"error": "transcriptions require an ASR model"})
		return
	}
	modelParam, err := service.ResolveModelParam(paths.RuntimeID, paths.ModelName, 0, -1, c.PostForm("compute"), "", c.PostForm("power_mode"), service.Chipset(), types.SpecParam{})
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	acquired, err := service.KeepAliveGet[geniex_sdk.ASR](model, modelParam, nil)
	if writeKeepAliveError(c, err) {
		return
	}

	file, err := c.FormFile("file")
	if err == http.ErrMissingFile {
		c.JSON(http.StatusOK, nil) // warm up
		return
	}
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "failed to read file: " + err.Error()})
		return
	}
	tmp, err := os.CreateTemp("", "geniex-asr-*"+filepath.Ext(file.Filename))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	tmp.Close()
	defer os.Remove(tmp.Name())
	if err := c.SaveUploadedFile(file, tmp.Name()); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	granularities := c.PostFormArray("timestamp_granularities[]")
	timestamps := "none"
	if format == "verbose_json" {
		timestamps = "segment"
		if slices.Contains(granularities, "word") {
			timestamps = "word"
		}
	}
	var beam int32
	if b := c.PostForm("beam_size"); b != "" {
		n, err := strconv.ParseInt(b, 10, 32)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "beam_size: " + err.Error()})
			return
		}
		beam = int32(n)
	}

	res, err := acquired.Model.Transcribe(geniex_sdk.AsrTranscribeInput{
		AudioPath: tmp.Name(),
		Language:  c.PostForm("language"),
		Config:    &geniex_sdk.AsrConfig{Timestamps: timestamps, BeamSize: beam},
	})
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, geniex_sdk.ErrAsrAudioFormat) || errors.Is(err, geniex_sdk.ErrAsrLanguage) || errors.Is(err, geniex_sdk.ErrCommonInvalidInput) {
			status = http.StatusBadRequest
		}
		c.JSON(status, gin.H{"error": err.Error(), "code": geniex_sdk.SDKErrorCode(err)})
		return
	}

	switch format {
	case "text":
		c.String(http.StatusOK, res.Transcript)
	case "json":
		c.JSON(http.StatusOK, gin.H{"text": res.Transcript})
	default:
		out := gin.H{"task": "transcribe", "text": res.Transcript}
		if lang := c.PostForm("language"); lang != "" {
			out["language"] = lang
		}
		if n := len(res.Units); n > 0 {
			out["duration"] = res.Units[n-1].End
		}
		if timestamps == "word" {
			words := make([]transcriptionWord, len(res.Units))
			for i, u := range res.Units {
				words[i] = transcriptionWord{Word: strings.TrimSpace(u.Text), Start: u.Start, End: u.End}
			}
			out["words"] = words
		} else {
			segments := make([]transcriptionSegment, len(res.Units))
			for i, u := range res.Units {
				segments[i] = transcriptionSegment{ID: i, Start: u.Start, End: u.End, Text: u.Text}
			}
			out["segments"] = segments
		}
		c.JSON(http.StatusOK, out)
	}
}
