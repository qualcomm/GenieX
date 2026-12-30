// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package common

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path"
	"regexp"
	"strings"

	"github.com/bytedance/sonic"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
	"github.com/qualcomm/GenieX/cli/internal/render"
	"github.com/qualcomm/GenieX/cli/internal/thinkfsm"
)

var (
	ErrNoAudio = errors.New("no audio file provided")
	ErrNoImage = errors.New("no image file provided")
)

type Processor struct {
	ParseFile bool

	Verbose  bool
	TestMode bool

	GetPrompt func() (string, error)
	Run       func(prompt string, images, audios []string, onToken func(string) bool) (string, geniex_sdk.ProfileData, error)
	Reset     func() error

	splitter        *thinkfsm.Splitter
	endsWithNewline bool
	newlinesToSkip  int
}

func (p *Processor) Process() error {
	var stopGen bool
	go func() {
		cSignal := make(chan os.Signal, 1)
		signal.Notify(cSignal, os.Interrupt)
		for range cSignal {
			slog.Warn("interrupt signal received")
			stopGen = true
		}
	}()

	for {
		line, err := p.GetPrompt()
		slog.Debug("GetPrompt", "line", line, "err", err)

		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}

		var prompt string
		var images, audios []string
		if p.ParseFile {
			var parseErr error
			prompt, images, audios, parseErr = p.parseFiles(line)
			if parseErr != nil {
				fmt.Println(render.GetTheme().Error.Sprintf("Error: %s", parseErr))
				fmt.Println()
				continue
			}
		} else {
			prompt = line
		}

		// run async
		firstToken := true
		spin := render.NewSpinner("encoding...") // merge into fsm
		spin.Start()

		p.splitter = thinkfsm.New()
		p.endsWithNewline = false
		p.newlinesToSkip = 0
		stopGen = false
		output, profileData, err := p.Run(prompt, images, audios, func(token string) bool {
			if firstToken {
				spin.Stop()
				firstToken = false
			}

			p.fsmEvent(token)
			return !stopGen
		})

		slog.Debug("profileData", "profileData", profileData)
		if p.TestMode {
			pd, _ := sonic.MarshalString(map[string]any{
				"Input":   line,
				"Output":  output,
				"Profile": profileData,
				"Error":   err,
			})
			fmt.Fprintln(os.Stderr, pd)
		}

		// reset spin when no token received
		if firstToken {
			spin.Stop()
		}

		// reset color
		render.GetTheme().Reset()
		fmt.Println()
		fmt.Println()
		p.printProfile(profileData)

		switch {
		case err == nil:
		case errors.Is(err, ErrNoAudio):
			fmt.Println(render.GetTheme().Error.Sprintf("No audio file provided, please provide an audio file or use /mic command"))
			fmt.Println()
		case errors.Is(err, ErrNoImage):
			fmt.Println(render.GetTheme().Error.Sprintf("No image file provided, please provide an image file"))
			fmt.Println()
		case errors.Is(err, geniex_sdk.ErrLlmGenerationPromptTooLong):
			if p.Reset != nil {
				if resetErr := p.Reset(); resetErr != nil {
					return resetErr
				}
			}
			fmt.Println(render.GetTheme().Error.Sprintf("Prompt is longer than the context window; conversation is reset."))
			fmt.Println(render.GetTheme().Error.Sprintf("Raise it with --nctx <N> (llama_cpp; larger uses more memory), or add --sliding-window (qairt)."))
			fmt.Println()
		case errors.Is(err, geniex_sdk.ErrLlmTokenizationContextLength):
			if p.Reset != nil {
				if resetErr := p.Reset(); resetErr != nil {
					return resetErr
				}
			}
			fmt.Println(render.GetTheme().Error.Sprintf("Model context length exceeded; conversation is reset."))
			fmt.Println(render.GetTheme().Error.Sprintf("Raise it with --nctx <N> (llama_cpp; larger uses more memory), or add --sliding-window (qairt)."))
			fmt.Println()
		default:
			return err
		}
	}
}

// file name parse

var fileRegex = regexp.MustCompile(`(?:[a-zA-Z]:)?(?:\./|/|\\)[\S\\ ]+?\.(?i:jpg|jpeg|png|webp|mp3|wav)\b`)

var shellUnescaper = strings.NewReplacer(
	`\ `, ` `,
	`\(`, `(`,
	`\)`, `)`,
	`\[`, `[`,
	`\]`, `]`,
	`\{`, `{`,
	`\}`, `}`,
	`\$`, `$`,
	`\&`, `&`,
	`\;`, `;`,
	`\'`, `'`,
	`\\`, `\`,
	`\*`, `*`,
	`\?`, `?`,
	`\~`, `~`,
)

func (p *Processor) parseFiles(prompt string) (string, []string, []string, error) {
	files := fileRegex.FindAllString(prompt, -1)
	images := make([]string, 0, len(files))
	audios := make([]string, 0, len(files))

	for _, file := range files {
		realFile := shellUnescaper.Replace(file)

		if _, err := os.Stat(realFile); err != nil {
			return "", nil, nil, fmt.Errorf("file not found: %s", realFile)
		}

		switch strings.ToLower(path.Ext(realFile)) {
		case ".mp3", ".wav":
			audios = append(audios, realFile)
			slog.Debug("add audio", "file", realFile)
		default:
			images = append(images, realFile)
			slog.Debug("add image", "file", realFile)
		}

		for _, quoted := range []string{`"` + file + `"`, `'` + file + `'`, `"` + realFile + `"`, `'` + realFile + `'`} {
			prompt = strings.ReplaceAll(prompt, quoted, "")
		}
		prompt = strings.ReplaceAll(prompt, file, "")
	}
	return strings.TrimSpace(prompt), images, audios, nil
}

// output parse

// fsmEvent routes one generated token through the shared think splitter,
// decorating reasoning spans with colored <think> tags for the terminal. The
// server drives the same splitter to fill reasoning_content instead.
func (p *Processor) fsmEvent(token string) {
	ev := p.splitter.Feed(token)
	switch ev.Kind {
	case thinkfsm.EnterThinking:
		render.GetTheme().Set(render.GetTheme().ThinkOutput)
		fmt.Print("<think>\n")
		p.endsWithNewline = true
		p.newlinesToSkip = 1
		if token == "\n" {
			p.newlinesToSkip = 0
		}
	case thinkfsm.LeaveThinking:
		if !p.endsWithNewline {
			fmt.Print("\n")
		}
		fmt.Print("</think>\n\n")
		p.newlinesToSkip = 2
		render.GetTheme().Set(render.GetTheme().ModelOutput)
	case thinkfsm.Thinking, thinkfsm.Content:
		for p.newlinesToSkip > 0 && strings.HasPrefix(ev.Text, "\n") {
			ev.Text = ev.Text[1:]
			p.newlinesToSkip--
		}
		if ev.Text != "" {
			p.newlinesToSkip = 0
			p.endsWithNewline = strings.HasSuffix(ev.Text, "\n")
		}
		fmt.Print(ev.Text)
	}
}

// print profile data

func (p *Processor) printProfile(pd geniex_sdk.ProfileData) {
	var text string

	if p.Verbose {
		text = fmt.Sprintf(
			strings.TrimSpace(`
total time:     %fs
ttft:           %fs
			`),
			float64(pd.TotalTimeUs())/1e6,
			float64(pd.TTFT)/1e6,
		)

		// media time is part of ttft (ttft ≈ media time + prompt time),
		// so it precedes the prefill lines to match the time order.
		if pd.MediaTime > 0 {
			text += fmt.Sprintf("\nmedia time:     %fs", float64(pd.MediaTime)/1e6)
		}

		text += "\n" + fmt.Sprintf(
			strings.TrimSpace(`
prompt time:    %fs
prompt tokens:  %d token(s)
prompt speed:   %f tok/s
decode time:    %fs
decode tokens:  %d token(s)
decode speed:   %f tok/s
stop reason:    %s
			`),
			float64(pd.PromptTime)/1e6,
			pd.PromptTokens,
			pd.PrefillSpeed,
			float64(pd.DecodeTime)/1e6,
			pd.GeneratedTokens,
			pd.DecodingSpeed,
			pd.StopReason,
		)

		if pd.DraftNTotal > 0 {
			text += fmt.Sprintf("\ndraft accept:   %d/%d (%.1f%%)",
				pd.DraftNAccepted,
				pd.DraftNTotal,
				100.0*float64(pd.DraftNAccepted)/float64(pd.DraftNTotal))
		}

	} else {
		if pd.DecodingSpeed != 0 {
			text = fmt.Sprintf("— %.1f tok/s • %d tok • %.1f s first token",
				pd.DecodingSpeed,
				pd.GeneratedTokens,
				float64(pd.TTFT)/1e6)
			if pd.DraftNTotal > 0 {
				text += fmt.Sprintf(" • %.0f%% accept", 100.0*float64(pd.DraftNAccepted)/float64(pd.DraftNTotal))
			}
			text += " —"

		} else {
			if pd.TotalTimeUs() != 0 {
				text = fmt.Sprintf("- %.1f s -",
					float64(pd.TotalTimeUs())/1e6,
				)
			}
		}
	}
	if text == "" {
		return
	}

	fmt.Println(render.GetTheme().Profile.Sprint(text))
	fmt.Println()
}
