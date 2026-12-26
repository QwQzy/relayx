package tests

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/qwqzy/relayx"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol/anthropic"
	"github.com/qwqzy/relayx/protocol/gemini"
	"github.com/qwqzy/relayx/protocol/openai/chat"
	"github.com/qwqzy/relayx/protocol/openai/responses"
)

const (
	samplePNGBase64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
	samplePDFBase64 = "JVBERi0xLjQKMSAwIG9iago8PD4+CmVuZG9iag=="
	sampleWAVBase64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="
	sampleMP4Base64 = "AAAAIGZ0eXBpc29tAAACAGlzb21pc28y"
)

func TestMultimodalImageAndPDFRequestMatrix(t *testing.T) {
	ctx := context.Background()

	// Build equivalent multimodal requests (text + base64 PNG image + base64 PDF document) across all 4 protocols.
	samples := map[ir.Protocol]any{
		ir.ProtocolOpenAIChat: &chat.Request{
			Model: "gpt-5",
			Messages: []chat.Message{{
				Role: "user",
				Content: chat.PartsContent([]chat.ContentPart{
					{Type: "text", Text: "Analyze this chart and PDF."},
					{Type: "image_url", ImageURL: &chat.ImageURL{URL: "data:image/png;base64," + samplePNGBase64, Detail: "high"}},
					{Type: "file", File: &chat.FilePart{FileData: "data:application/pdf;base64," + samplePDFBase64, Filename: "report.pdf"}},
				}),
			}},
		},
		ir.ProtocolOpenAIResponses: &responses.Request{
			Model: "gpt-5",
			Input: responses.Input{Items: []responses.InputItem{{
				Type: "message",
				Role: "user",
				Content: responses.PartsItemContent([]responses.ContentItem{
					{Type: "input_text", Text: "Analyze this chart and PDF."},
					{Type: "input_image", ImageURL: "data:image/png;base64," + samplePNGBase64, Detail: "high"},
					{Type: "input_file", FileData: "data:application/pdf;base64," + samplePDFBase64, Filename: "report.pdf"},
				}),
			}}},
		},
		ir.ProtocolAnthropic: &anthropic.Request{
			Model:     "claude-sonnet-4-5",
			MaxTokens: 1024,
			Messages: []anthropic.Message{{
				Role: "user",
				Content: anthropic.BlocksContent([]anthropic.ContentBlock{
					{Type: "text", Text: "Analyze this chart and PDF."},
					{Type: "image", Source: &anthropic.MediaSource{Type: "base64", MediaType: "image/png", Data: samplePNGBase64}},
					{Type: "document", Title: "report.pdf", Source: &anthropic.MediaSource{Type: "base64", MediaType: "application/pdf", Data: samplePDFBase64}},
				}),
			}},
		},
		ir.ProtocolGemini: &gemini.Request{
			Contents: []gemini.Content{{
				Role: "user",
				Parts: []gemini.Part{
					{Text: "Analyze this chart and PDF."},
					{InlineData: &gemini.Blob{MIMEType: "image/png", Data: samplePNGBase64}},
					{InlineData: &gemini.Blob{MIMEType: "application/pdf", Data: samplePDFBase64, DisplayName: "report.pdf"}},
				},
			}},
		},
	}

	for _, from := range allProtocols {
		for _, to := range allProtocols {
			t.Run(string(from)+"_to_"+string(to), func(t *testing.T) {
				res, err := relayx.ConvertRequest(ctx, from, to, samples[from], nil)
				if err != nil {
					t.Fatalf("ConvertRequest(%s -> %s) failed: %v", from, to, err)
				}
				raw, err := json.Marshal(res.Value)
				if err != nil {
					t.Fatalf("marshal target: %v", err)
				}

				back, err := relayx.ConvertRequestBytes(ctx, to, from, raw, nil)
				if err != nil {
					t.Fatalf("round-trip(%s -> %s): %v", to, from, err)
				}

				var gotText, gotImg, gotPDF bool
				for _, m := range back.IR.Messages {
					for _, p := range m.Content {
						switch p.Type {
						case ir.ContentTypeText:
							if strings.Contains(p.Text, "Analyze this chart") {
								gotText = true
							}
						case ir.ContentTypeImage:
							if p.Media != nil && p.Media.Data == samplePNGBase64 && p.Media.MediaType == "image/png" {
								gotImg = true
							}
						case ir.ContentTypeFile:
							if p.Media != nil && p.Media.Data == samplePDFBase64 && p.Media.MediaType == "application/pdf" {
								gotPDF = true
							}
						}
					}
				}
				if !gotText || !gotImg || !gotPDF {
					t.Fatalf("multimodal content lost in %s -> %s: text=%v img=%v pdf=%v (target=%s)",
						from, to, gotText, gotImg, gotPDF, string(raw))
				}
			})
		}
	}
}

func TestMultimodalAudioConversionAndAnthropicDiagnostic(t *testing.T) {
	ctx := context.Background()

	// Chat input_audio -> Responses input_audio -> Gemini inlineData -> back to Chat input_audio
	chatReq := &chat.Request{
		Model: "gpt-5",
		Messages: []chat.Message{{
			Role: "user",
			Content: chat.PartsContent([]chat.ContentPart{
				{Type: "text", Text: "Transcribe this clip."},
				{Type: "input_audio", InputAudio: &chat.InputAudio{Data: sampleWAVBase64, Format: "wav"}},
			}),
		}},
	}

	// Chat -> Responses
	respRes, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIChat, ir.ProtocolOpenAIResponses, chatReq, nil)
	if err != nil {
		t.Fatalf("chat -> responses audio: %v", err)
	}
	rReq := respRes.Value.(*responses.Request)
	var foundRespAudio bool
	for _, it := range rReq.Input.Items {
		for _, p := range it.Content.Parts {
			if p.Type == "input_audio" && strings.HasPrefix(p.AudioURL, "data:audio/wav;base64,"+sampleWAVBase64) {
				foundRespAudio = true
			}
		}
	}
	if !foundRespAudio {
		t.Fatalf("expected responses input_audio data URL, got %+v", rReq.Input.Items)
	}

	// Responses -> Gemini
	gemRes, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIResponses, ir.ProtocolGemini, rReq, nil)
	if err != nil {
		t.Fatalf("responses -> gemini audio: %v", err)
	}
	gReq := gemRes.Value.(*gemini.Request)
	var foundGemAudio bool
	for _, c := range gReq.Contents {
		for _, p := range c.Parts {
			if p.InlineData != nil && p.InlineData.MIMEType == "audio/wav" && p.InlineData.Data == sampleWAVBase64 {
				foundGemAudio = true
			}
		}
	}
	if !foundGemAudio {
		t.Fatalf("expected gemini inlineData audio/wav, got %+v", gReq.Contents)
	}

	// Gemini -> Chat
	chatBack, err := relayx.ConvertRequest(ctx, ir.ProtocolGemini, ir.ProtocolOpenAIChat, gReq, nil)
	if err != nil {
		t.Fatalf("gemini -> chat audio: %v", err)
	}
	cReq := chatBack.Value.(*chat.Request)
	var foundChatAudio bool
	for _, m := range cReq.Messages {
		for _, p := range m.Content.Parts {
			if p.Type == "input_audio" && p.InputAudio != nil && p.InputAudio.Format == "wav" && p.InputAudio.Data == sampleWAVBase64 {
				foundChatAudio = true
			}
		}
	}
	if !foundChatAudio {
		t.Fatalf("expected chat input_audio wav, got %+v", cReq.Messages)
	}

	// Chat audio -> Anthropic should report SeverityError diagnostic (and fail under LossPolicySafe)
	_, err = relayx.ConvertRequest(ctx, ir.ProtocolOpenAIChat, ir.ProtocolAnthropic, chatReq, &relayx.Options{
		LossPolicy: ir.LossPolicySafe,
	})
	if err == nil {
		t.Fatalf("expected ConversionLossError when sending audio to Anthropic under LossPolicySafe")
	}
}

func TestMultimodalPlainTextDocumentAndVideoMetadata(t *testing.T) {
	ctx := context.Background()

	// Anthropic plain text document -> Gemini inlineData -> Anthropic plain text document
	anthReq := &anthropic.Request{
		Model:     "claude-sonnet-4-5",
		MaxTokens: 1024,
		Messages: []anthropic.Message{{
			Role: "user",
			Content: anthropic.BlocksContent([]anthropic.ContentBlock{
				{
					Type:    "document",
					Title:   "notes.txt",
					Context: "Meeting notes from Q4",
					Source:  &anthropic.MediaSource{Type: "text", MediaType: "text/plain", Data: "Action item: ship multimodal"},
				},
			}),
		}},
	}

	gemRes, err := relayx.ConvertRequest(ctx, ir.ProtocolAnthropic, ir.ProtocolGemini, anthReq, nil)
	if err != nil {
		t.Fatalf("anthropic plain-text doc -> gemini: %v", err)
	}
	gReq := gemRes.Value.(*gemini.Request)
	blob := gReq.Contents[0].Parts[0].InlineData
	if blob == nil || blob.MIMEType != "text/plain" {
		t.Fatalf("expected text/plain inlineData, got %+v", blob)
	}
	decoded, err := base64.StdEncoding.DecodeString(blob.Data)
	if err != nil || string(decoded) != "Action item: ship multimodal" {
		t.Fatalf("expected decoded plain text match, got %q err=%v", string(decoded), err)
	}

	// Gemini -> Anthropic recovers native PlainTextSource
	anthBack, err := relayx.ConvertRequest(ctx, ir.ProtocolGemini, ir.ProtocolAnthropic, gReq, nil)
	if err != nil {
		t.Fatalf("gemini -> anthropic plain-text doc: %v", err)
	}
	aReq := anthBack.Value.(*anthropic.Request)
	src := aReq.Messages[0].Content.Blocks[0].Source
	if src == nil || src.Type != "text" || src.Data != "Action item: ship multimodal" {
		t.Fatalf("expected Anthropic text document source restored, got %+v", src)
	}

	// Gemini videoMetadata round-trip
	fps := 2.0
	gemVid := &gemini.Request{
		Contents: []gemini.Content{{
			Role: "user",
			Parts: []gemini.Part{{
				InlineData:    &gemini.Blob{MIMEType: "video/mp4", Data: sampleMP4Base64},
				VideoMetadata: &gemini.VideoMetadata{StartOffset: "10s", EndOffset: "25s", FPS: &fps},
			}},
		}},
	}
	gemVidBack, err := relayx.ConvertRequest(ctx, ir.ProtocolGemini, ir.ProtocolGemini, gemVid, nil)
	if err != nil {
		t.Fatalf("gemini video round-trip: %v", err)
	}
	vm := gemVidBack.Value.(*gemini.Request).Contents[0].Parts[0].VideoMetadata
	if vm == nil || vm.StartOffset != "10s" || vm.EndOffset != "25s" || vm.FPS == nil || *vm.FPS != 2.0 {
		t.Fatalf("videoMetadata not preserved: %+v", vm)
	}
}

func TestMultimodalURLResolutionWithMediaResolver(t *testing.T) {
	ctx := context.Background()

	resolverCalls := 0
	resolver := ir.MediaResolverFunc(func(_ context.Context, rawURL string) (*ir.ResolvedMedia, error) {
		resolverCalls++
		if rawURL != "https://example.com/chart.png" {
			t.Fatalf("unexpected url: %s", rawURL)
		}
		return &ir.ResolvedMedia{MediaType: "image/png", Data: samplePNGBase64}, nil
	})

	chatReq := &chat.Request{
		Model: "gpt-5",
		Messages: []chat.Message{{
			Role: "user",
			Content: chat.PartsContent([]chat.ContentPart{
				{Type: "image_url", ImageURL: &chat.ImageURL{URL: "https://example.com/chart.png"}},
			}),
		}},
	}

	res, err := relayx.ConvertRequest(ctx, ir.ProtocolOpenAIChat, ir.ProtocolGemini, chatReq, &relayx.Options{
		MediaResolver: resolver,
	})
	if err != nil {
		t.Fatalf("chat URL -> gemini with resolver: %v", err)
	}
	if resolverCalls != 1 {
		t.Fatalf("expected 1 resolver call, got %d", resolverCalls)
	}
	gReq := res.Value.(*gemini.Request)
	if gReq.Contents[0].Parts[0].InlineData == nil || gReq.Contents[0].Parts[0].InlineData.Data != samplePNGBase64 {
		t.Fatalf("expected resolved inlineData blob, got %+v", gReq.Contents[0].Parts[0])
	}
}

func TestMultimodalToolResultAndImageOutput(t *testing.T) {
	ctx := context.Background()

	// Anthropic tool_result containing an image -> Gemini FunctionResponse.Parts -> Responses function_call_output
	anthReq := &anthropic.Request{
		Model:     "claude-sonnet-4-5",
		MaxTokens: 1024,
		Messages: []anthropic.Message{
			{
				Role: "assistant",
				Content: anthropic.BlocksContent([]anthropic.ContentBlock{
					{Type: "tool_use", ID: "call_ss_1", Name: "take_screenshot", Input: json.RawMessage(`{}`)},
				}),
			},
			{
				Role: "user",
				Content: anthropic.BlocksContent([]anthropic.ContentBlock{{
					Type:      "tool_result",
					ToolUseID: "call_ss_1",
					Content: ptr(anthropic.BlocksContent([]anthropic.ContentBlock{
						{Type: "text", Text: "Captured screen"},
						{Type: "image", Source: &anthropic.MediaSource{Type: "base64", MediaType: "image/png", Data: samplePNGBase64}},
					})),
				}}),
			},
		},
	}

	gemRes, err := relayx.ConvertRequest(ctx, ir.ProtocolAnthropic, ir.ProtocolGemini, anthReq, nil)
	if err != nil {
		t.Fatalf("anthropic multimodal tool_result -> gemini: %v", err)
	}
	gReq := gemRes.Value.(*gemini.Request)
	fr := gReq.Contents[1].Parts[0].FunctionResponse
	if fr == nil || len(fr.Parts) != 1 || fr.Parts[0].InlineData == nil || fr.Parts[0].InlineData.Data != samplePNGBase64 {
		t.Fatalf("expected Gemini multimodal FunctionResponse.Parts with PNG, got %+v", fr)
	}

	// Gemini multimodal tool_result -> Responses function_call_output with input_image
	respRes, err := relayx.ConvertRequest(ctx, ir.ProtocolGemini, ir.ProtocolOpenAIResponses, gReq, nil)
	if err != nil {
		t.Fatalf("gemini multimodal tool_result -> responses: %v", err)
	}
	rReq := respRes.Value.(*responses.Request)
	var foundToolImg bool
	for _, it := range rReq.Input.Items {
		if it.Type == "function_call_output" {
			for _, p := range it.Output.Parts {
				if p.Type == "input_image" && strings.Contains(p.ImageURL, samplePNGBase64) {
					foundToolImg = true
				}
			}
		}
	}
	if !foundToolImg {
		t.Fatalf("expected Responses function_call_output to preserve input_image, got %+v", rReq.Input.Items)
	}

	// Generated image response: Gemini inlineData output <-> Responses image_generation_call (non-stream & stream)
	gemImgResp := &gemini.Response{
		ResponseID:   "gem_img_1",
		ModelVersion: "gemini-2.5-flash-image",
		Candidates: []gemini.Candidate{{
			Index: 0,
			Content: &gemini.Content{
				Role: "model",
				Parts: []gemini.Part{
					{Text: "Here is your generated image."},
					{InlineData: &gemini.Blob{MIMEType: "image/png", Data: samplePNGBase64}},
				},
			},
			FinishReason: "STOP",
		}},
	}
	rImgRes, err := relayx.ConvertResponse(ctx, ir.ProtocolGemini, ir.ProtocolOpenAIResponses, gemImgResp, nil)
	if err != nil {
		t.Fatalf("gemini image resp -> responses: %v", err)
	}
	rImg := rImgRes.Value.(*responses.Response)
	var foundIG bool
	for _, outItem := range rImg.Output {
		if outItem.Type == "image_generation_call" && outItem.Result == samplePNGBase64 {
			foundIG = true
		}
	}
	if !foundIG {
		t.Fatalf("expected Responses image_generation_call item, got %+v", rImg.Output)
	}

	// Streaming generated image: Gemini -> Responses
	sc, err := relayx.NewStreamConverter(ir.ProtocolGemini, ir.ProtocolOpenAIResponses, &relayx.Options{EmitSequenceNumber: true})
	if err != nil {
		t.Fatalf("NewStreamConverter: %v", err)
	}
	defer sc.Close()

	rawChunk, _ := json.Marshal(gemImgResp)
	frames, err := sc.PushBytes(ctx, rawChunk)
	if err != nil {
		t.Fatalf("PushBytes: %v", err)
	}
	tail, err := sc.FinalizeBytes(ctx)
	if err != nil {
		t.Fatalf("FinalizeBytes: %v", err)
	}
	frames = append(frames, tail...)

	var streamedIG bool
	for _, f := range frames {
		if strings.Contains(string(f.Data), `"image_generation_call"`) && strings.Contains(string(f.Data), samplePNGBase64) {
			streamedIG = true
		}
	}
	if !streamedIG {
		t.Fatalf("expected streamed image_generation_call event from Gemini inlineData")
	}
}
