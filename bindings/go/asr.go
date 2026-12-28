// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package geniex_sdk

/*
#include <stdlib.h>
#include "geniex.h"
*/
import "C"

import (
	"log/slog"
	"unsafe"
)

type AsrCreateInput struct {
	ModelPath string
	Config    ModelConfig
	RuntimeID string
	DeviceID  string
}

func (aci AsrCreateInput) toCPtr() *C.geniex_AsrCreateInput {
	cPtr := (*C.geniex_AsrCreateInput)(cMalloc(C.sizeof_geniex_AsrCreateInput))
	*cPtr = C.geniex_AsrCreateInput{
		model_path: cStringIfSet(aci.ModelPath),
		plugin_id:  cStringIfSet(aci.RuntimeID),
		device_id:  cStringIfSet(aci.DeviceID),
	}
	aci.Config.fillC(&cPtr.config)
	return cPtr
}

func freeAsrCreateInput(cPtr *C.geniex_AsrCreateInput) {
	if cPtr == nil {
		return
	}
	cFreeIfSet(unsafe.Pointer(cPtr.model_path))
	cFreeIfSet(unsafe.Pointer(cPtr.plugin_id))
	cFreeIfSet(unsafe.Pointer(cPtr.device_id))
	freeCModelConfig(&cPtr.config)
	C.free(unsafe.Pointer(cPtr))
}

// AsrConfig selects timestamps ("none", "segment" or "word") and the beam width (0 = plugin default, 1 = greedy).
type AsrConfig struct {
	Timestamps string
	BeamSize   int32
}

type AsrTranscribeInput struct {
	AudioPath string
	Language  string // ISO 639-1, "" or "auto" to detect
	Config    *AsrConfig
}

func (ati AsrTranscribeInput) toCPtr() *C.geniex_AsrTranscribeInput {
	cPtr := (*C.geniex_AsrTranscribeInput)(cMalloc(C.sizeof_geniex_AsrTranscribeInput))
	cPtr.audio_path = cStringIfSet(ati.AudioPath)
	cPtr.language = cStringIfSet(ati.Language)
	if ati.Config != nil {
		cfg := (*C.geniex_AsrConfig)(cMalloc(C.sizeof_geniex_AsrConfig))
		cfg.timestamps = cStringIfSet(ati.Config.Timestamps)
		cfg.beam_size = C.int32_t(ati.Config.BeamSize)
		cPtr.config = cfg
	}
	return cPtr
}

func freeAsrTranscribeInput(cPtr *C.geniex_AsrTranscribeInput) {
	if cPtr == nil {
		return
	}
	cFreeIfSet(unsafe.Pointer(cPtr.audio_path))
	cFreeIfSet(unsafe.Pointer(cPtr.language))
	if cPtr.config != nil {
		cFreeIfSet(unsafe.Pointer(cPtr.config.timestamps))
		C.free(unsafe.Pointer(cPtr.config))
	}
	C.free(unsafe.Pointer(cPtr))
}

// AsrUnit is one timestamped segment or word.
type AsrUnit struct {
	Text       string
	Start      float32
	End        float32
	Confidence float32
}

type AsrTranscribeOutput struct {
	Transcript  string
	Units       []AsrUnit
	ProfileData ProfileData
}

// LCOV_EXCL_START

func newAsrTranscribeOutputFromCPtr(c *C.geniex_AsrTranscribeOutput) AsrTranscribeOutput {
	out := AsrTranscribeOutput{
		Transcript:  C.GoString(c.result.transcript),
		ProfileData: newProfileDataFromCPtr(c.profile_data),
	}
	n := int(c.result.unit_count)
	if n == 0 || c.result.unit_texts == nil {
		return out
	}
	texts := unsafe.Slice(c.result.unit_texts, n)
	stamps := unsafe.Slice(c.result.timestamps, 2*n)
	scores := unsafe.Slice(c.result.confidence_scores, n)
	out.Units = make([]AsrUnit, n)
	for i := range n {
		out.Units[i] = AsrUnit{
			Text:       C.GoString(texts[i]),
			Start:      float32(stamps[2*i]),
			End:        float32(stamps[2*i+1]),
			Confidence: float32(scores[i]),
		}
	}
	return out
}

func freeAsrTranscribeOutput(c *C.geniex_AsrTranscribeOutput) {
	free(unsafe.Pointer(c.result.transcript))
	if c.result.unit_texts != nil {
		for _, t := range unsafe.Slice(c.result.unit_texts, int(c.result.unit_count)) {
			free(unsafe.Pointer(t))
		}
		free(unsafe.Pointer(c.result.unit_texts))
	}
	free(unsafe.Pointer(c.result.timestamps))
	free(unsafe.Pointer(c.result.confidence_scores))
}

type ASR struct {
	ptr *C.geniex_ASR
}

func NewASR(input AsrCreateInput) (*ASR, error) {
	slog.Debug("NewASR called", "input", input)

	cInput := input.toCPtr()
	defer freeAsrCreateInput(cInput)

	var cHandle *C.geniex_ASR
	res := C.geniex_asr_create(cInput, &cHandle)
	if res < 0 {
		return nil, SDKError(res)
	}
	return &ASR{ptr: cHandle}, nil
}

func (a *ASR) Destroy() error {
	slog.Debug("Destroy called", "ptr", a.ptr)
	if a.ptr == nil {
		return nil
	}
	res := C.geniex_asr_destroy(a.ptr)
	if res < 0 {
		return SDKError(res)
	}
	a.ptr = nil
	return nil
}

func (a *ASR) Transcribe(input AsrTranscribeInput) (*AsrTranscribeOutput, error) {
	slog.Debug("Transcribe called", "input", input)
	if a.ptr == nil {
		return nil, SDKError(C.GENIEX_ERROR_COMMON_INVALID_INPUT)
	}

	cInput := input.toCPtr()
	defer freeAsrTranscribeInput(cInput)

	var cOutput C.geniex_AsrTranscribeOutput
	defer freeAsrTranscribeOutput(&cOutput)

	res := C.geniex_asr_transcribe(a.ptr, cInput, &cOutput)
	if res < 0 {
		return nil, SDKError(res)
	}
	output := newAsrTranscribeOutputFromCPtr(&cOutput)
	return &output, nil
}

func (a *ASR) ListSupportedLanguages() ([]string, error) {
	if a.ptr == nil {
		return nil, SDKError(C.GENIEX_ERROR_COMMON_INVALID_INPUT)
	}
	var cOutput C.geniex_AsrListSupportedLanguagesOutput
	res := C.geniex_asr_list_supported_languages(a.ptr, nil, &cOutput)
	if res < 0 {
		return nil, SDKError(res)
	}
	defer free(unsafe.Pointer(cOutput.language_codes))
	codes := make([]string, int(cOutput.language_count))
	for i, c := range unsafe.Slice(cOutput.language_codes, int(cOutput.language_count)) {
		codes[i] = C.GoString(c)
	}
	return codes, nil
}

// LCOV_EXCL_STOP
