package gemini

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

// Adapter implements protocol.Adapter for Google Gemini generateContent API.
type Adapter struct{}

func New() *Adapter { return &Adapter{} }

func (a *Adapter) Protocol() ir.Protocol { return ir.ProtocolGemini }

func (a *Adapter) DecodeRequestBytes(c *protocol.ConvertContext, data []byte) (*ir.Request, error) {
	var req Request
	if err := codec.Unmarshal(data, &req); err != nil {
		return nil, fmt.Errorf("gemini: unmarshal request: %w", err)
	}
	return a.DecodeRequest(c, &req)
}

func (a *Adapter) DecodeRequest(c *protocol.ConvertContext, v any) (*ir.Request, error) {
	req, ok := v.(*Request)
	if !ok || req == nil {
		return nil, fmt.Errorf("gemini: expected *gemini.Request, got %T", v)
	}

	out := &ir.Request{
		SourceProtocol: ir.ProtocolGemini,
		Extensions: ir.RequestExtensions{
			CachedContent: req.CachedContent,
		},
	}
	if c.Options != nil && c.Options.Model != "" {
		out.Model = c.Options.Model
	}

	if len(req.SafetySettings) > 0 {
		out.Extensions.SafetySettings = make([]ir.SafetySetting, len(req.SafetySettings))
		for i, s := range req.SafetySettings {
			out.Extensions.SafetySettings[i] = ir.SafetySetting{
				Category:  s.Category,
				Threshold: s.Threshold,
			}
		}
	}

	if req.SystemInstruction != nil {
		for _, p := range req.SystemInstruction.Parts {
			out.System = append(out.System, decodePart(p, c))
		}
	}

	if gc := req.GenerationConfig; gc != nil {
		out.MaxTokens = gc.MaxOutputTokens
		out.Temperature = gc.Temperature
		out.TopP = gc.TopP
		out.TopK = gc.TopK
		out.StopSequences = append([]string(nil), gc.StopSequences...)
		out.CandidateCount = gc.CandidateCount
		out.Seed = gc.Seed
		out.PresencePenalty = gc.PresencePenalty
		out.FrequencyPenalty = gc.FrequencyPenalty
		out.Logprobs = gc.ResponseLogprobs
		out.TopLogprobs = gc.Logprobs
		out.Extensions.MediaResolution = gc.MediaResolution
		out.Extensions.ResponseModalities = gc.ResponseModalities
		out.Extensions.ImageConfig = gc.ImageConfig

		if gc.ThinkingConfig != nil {
			out.Reasoning = decodeThinkingConfig(gc.ThinkingConfig)
		}
		if gc.ResponseMIMEType == "application/json" || len(gc.ResponseJSONSchema) > 0 || len(gc.ResponseSchema) > 0 {
			schema := gc.ResponseJSONSchema
			if len(schema) == 0 {
				schema = gc.ResponseSchema
			}
			of := &ir.OutputFormat{
				MIMEType: gc.ResponseMIMEType,
				Schema:   schema,
			}
			if len(schema) > 0 {
				of.Type = ir.OutputFormatJSONSchema
			} else {
				of.Type = ir.OutputFormatJSONObject
			}
			out.OutputFormat = of
		}
	}

	// Tools
	for _, t := range req.Tools {
		for _, fd := range t.FunctionDeclarations {
			params := fd.ParametersJSONSchema
			if len(params) == 0 {
				params = fd.Parameters
			}
			out.Tools = append(out.Tools, ir.Tool{
				Kind:        ir.ToolKindFunction,
				Name:        fd.Name,
				Description: fd.Description,
				Parameters:  params,
			})
		}
		if len(t.GoogleSearch) > 0 || len(t.GoogleSearchRetrieval) > 0 {
			out.Tools = append(out.Tools, ir.Tool{
				Kind:      ir.ToolKindWebSearch,
				WebSearch: &ir.WebSearchConfig{},
			})
		}
		if len(t.CodeExecution) > 0 {
			out.Tools = append(out.Tools, ir.Tool{
				Kind:         ir.ToolKindCodeExecution,
				ProviderType: "codeExecution",
				Raw:          t.CodeExecution,
			})
		}
		if len(t.URLContext) > 0 {
			out.Tools = append(out.Tools, ir.Tool{
				Kind:         ir.ToolKindURLContext,
				ProviderType: "urlContext",
				Raw:          t.URLContext,
			})
		}
	}

	// ToolConfig
	if req.ToolConfig != nil && req.ToolConfig.FunctionCallingConfig != nil {
		fcc := req.ToolConfig.FunctionCallingConfig
		tc := &ir.ToolChoice{
			AllowedToolNames: append([]string(nil), fcc.AllowedFunctionNames...),
		}
		switch strings.ToUpper(fcc.Mode) {
		case "NONE":
			tc.Mode = ir.ToolChoiceNone
		case "ANY":
			if len(fcc.AllowedFunctionNames) == 1 {
				tc.Mode = ir.ToolChoiceTool
				tc.ToolName = fcc.AllowedFunctionNames[0]
				tc.ToolType = "function"
			} else {
				tc.Mode = ir.ToolChoiceRequired
			}
		default:
			tc.Mode = ir.ToolChoiceAuto
		}
		out.ToolChoice = tc
	}

	// Contents -> Messages
	for _, content := range req.Contents {
		role := ir.RoleUser
		if strings.EqualFold(content.Role, "model") {
			role = ir.RoleAssistant
		}
		parts := make([]ir.ContentPart, 0, len(content.Parts))
		for _, p := range content.Parts {
			parts = append(parts, decodePart(p, c))
		}
		out.Messages = append(out.Messages, ir.Message{
			Role:    role,
			Content: parts,
		})
	}

	return out, nil
}

func (a *Adapter) EncodeRequestBytes(c *protocol.ConvertContext, req *ir.Request) ([]byte, error) {
	dtoReq, err := a.EncodeRequest(c, req)
	if err != nil {
		return nil, err
	}
	return codec.Marshal(dtoReq)
}

func (a *Adapter) EncodeRequest(c *protocol.ConvertContext, req *ir.Request) (any, error) {
	if req == nil {
		return nil, fmt.Errorf("gemini: nil ir.Request")
	}

	out := &Request{
		CachedContent: req.Extensions.CachedContent,
	}

	// Safety settings
	safety := req.Extensions.SafetySettings
	if len(safety) == 0 && c.Options != nil && len(c.Options.GeminiDefaultSafetySettings) > 0 {
		safety = c.Options.GeminiDefaultSafetySettings
	}
	if len(safety) > 0 {
		out.SafetySettings = make([]SafetySetting, len(safety))
		for i, s := range safety {
			out.SafetySettings[i] = SafetySetting{Category: s.Category, Threshold: s.Threshold}
		}
	}

	// SystemInstruction
	if len(req.System) > 0 {
		parts, err := encodeParts(req.System, nil, c)
		if err != nil {
			return nil, err
		}
		if len(parts) > 0 {
			out.SystemInstruction = &Content{Parts: parts}
		}
	}

	// GenerationConfig
	gc := &GenerationConfig{
		StopSequences:      append([]string(nil), req.StopSequences...),
		ResponseModalities: req.Extensions.ResponseModalities,
		CandidateCount:     req.CandidateCount,
		MaxOutputTokens:    req.MaxTokens,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		TopK:               req.TopK,
		Seed:               req.Seed,
		PresencePenalty:    req.PresencePenalty,
		FrequencyPenalty:   req.FrequencyPenalty,
		ResponseLogprobs:   req.Logprobs,
		Logprobs:           req.TopLogprobs,
		MediaResolution:    req.Extensions.MediaResolution,
		ImageConfig:        req.Extensions.ImageConfig,
	}
	if req.Reasoning != nil {
		gc.ThinkingConfig = encodeThinkingConfig(req.Reasoning)
	}
	if req.OutputFormat != nil {
		switch req.OutputFormat.Type {
		case ir.OutputFormatJSONObject:
			gc.ResponseMIMEType = "application/json"
		case ir.OutputFormatJSONSchema:
			gc.ResponseMIMEType = "application/json"
			gc.ResponseJSONSchema = req.OutputFormat.Schema
		}
	}
	if !isEmptyGenerationConfig(gc) {
		out.GenerationConfig = gc
	}

	// Tools
	var funcDecls []FunctionDeclaration
	var hasWebSearch, hasCodeExec, hasURLContext bool
	for _, t := range req.Tools {
		switch t.Kind {
		case ir.ToolKindFunction, ir.ToolKindCustom:
			var ts *ir.ToolSessionState
			if c.Options != nil {
				ts = c.Options.ToolState
			}
			name := ts.FlattenToolName(t.Namespace, t.Name)
			fd := FunctionDeclaration{
				Name:        name,
				Description: t.Description,
			}
			if len(bytes.TrimSpace(t.Parameters)) > 0 {
				fd.ParametersJSONSchema = t.Parameters
			}
			funcDecls = append(funcDecls, fd)
		case ir.ToolKindWebSearch:
			hasWebSearch = true
		case ir.ToolKindCodeExecution:
			hasCodeExec = true
		case ir.ToolKindURLContext:
			hasURLContext = true
		default:
			c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "Gemini does not support hosted tool %q; omitted", t.Kind)
		}
	}
	if len(funcDecls) > 0 {
		out.Tools = append(out.Tools, Tool{FunctionDeclarations: funcDecls})
	}
	if hasWebSearch {
		out.Tools = append(out.Tools, Tool{GoogleSearch: json.RawMessage(`{}`)})
	}
	if hasCodeExec {
		out.Tools = append(out.Tools, Tool{CodeExecution: json.RawMessage(`{}`)})
	}
	if hasURLContext {
		out.Tools = append(out.Tools, Tool{URLContext: json.RawMessage(`{}`)})
	}

	// ToolConfig
	if req.ToolChoice != nil {
		fcc := &FunctionCallingConfig{}
		switch req.ToolChoice.Mode {
		case ir.ToolChoiceNone:
			fcc.Mode = "NONE"
		case ir.ToolChoiceRequired:
			fcc.Mode = "ANY"
			fcc.AllowedFunctionNames = append([]string(nil), req.ToolChoice.AllowedToolNames...)
		case ir.ToolChoiceTool:
			fcc.Mode = "ANY"
			fcc.AllowedFunctionNames = []string{req.ToolChoice.ToolName}
		default:
			fcc.Mode = "AUTO"
		}
		out.ToolConfig = &ToolConfig{FunctionCallingConfig: fcc}
	}

	// Build callID -> function name map so Gemini functionResponse always has a valid name.
	callNames := make(map[string]string)
	if c.Options != nil && c.Options.ToolState != nil {
		for k, v := range c.Options.ToolState.CallIDNames {
			callNames[k] = v
		}
	}
	for _, m := range req.Messages {
		for _, p := range m.Content {
			if p.Type == ir.ContentTypeToolCall && p.ToolCall != nil {
				id := p.ToolCall.CallID
				if id == "" {
					id = p.ToolCall.ID
				}
				if id != "" && p.ToolCall.Name != "" {
					callNames[id] = p.ToolCall.Name
				}
			}
		}
	}

	// Messages -> Contents (merge consecutive same-role turns)
	for _, m := range req.Messages {
		role := "user"
		if m.Role == ir.RoleAssistant {
			role = "model"
		}
		parts, err := encodeParts(m.Content, callNames, c)
		if err != nil {
			return nil, err
		}
		if len(parts) == 0 {
			continue
		}
		if n := len(out.Contents); n > 0 && out.Contents[n-1].Role == role {
			out.Contents[n-1].Parts = append(out.Contents[n-1].Parts, parts...)
			continue
		}
		out.Contents = append(out.Contents, Content{
			Role:  role,
			Parts: parts,
		})
	}

	return out, nil
}

func decodeThinkingConfig(tc *ThinkingConfig) *ir.ReasoningConfig {
	rc := &ir.ReasoningConfig{
		BudgetTokens:    tc.ThinkingBudget,
		IncludeThoughts: tc.IncludeThoughts,
	}
	if tc.ThinkingLevel != "" {
		rc.Effort = strings.ToLower(tc.ThinkingLevel)
	}
	if tc.ThinkingBudget != nil && *tc.ThinkingBudget == 0 {
		rc.Mode = ir.ReasoningModeDisabled
	} else {
		rc.Mode = ir.ReasoningModeEnabled
	}
	return rc
}

func encodeThinkingConfig(rc *ir.ReasoningConfig) *ThinkingConfig {
	tc := &ThinkingConfig{
		IncludeThoughts: rc.IncludeThoughts,
	}
	switch rc.Mode {
	case ir.ReasoningModeDisabled:
		zero := 0
		tc.ThinkingBudget = &zero
		f := false
		tc.IncludeThoughts = &f
		return tc
	}
	if rc.BudgetTokens != nil {
		b := *rc.BudgetTokens
		tc.ThinkingBudget = &b
	}
	if rc.Effort != "" {
		switch strings.ToLower(rc.Effort) {
		case "none":
			zero := 0
			tc.ThinkingBudget = &zero
		case "minimal":
			tc.ThinkingLevel = "MINIMAL"
		case "low":
			tc.ThinkingLevel = "LOW"
		case "medium":
			tc.ThinkingLevel = "MEDIUM"
		case "high", "max", "xhigh":
			tc.ThinkingLevel = "HIGH"
		}
	}
	if tc.IncludeThoughts == nil && (tc.ThinkingBudget != nil || tc.ThinkingLevel != "") {
		t := true
		tc.IncludeThoughts = &t
	}
	return tc
}

func decodePart(p Part, _ *protocol.ConvertContext) ir.ContentPart {
	if p.Thought {
		return ir.ContentPart{
			Type: ir.ContentTypeThinking,
			Thinking: &ir.ThinkingBlock{
				Text:      p.Text,
				Signature: p.ThoughtSignature,
			},
		}
	}
	if p.FunctionCall != nil {
		args := "{}"
		if len(p.FunctionCall.Args) > 0 {
			args = string(bytes.TrimSpace(p.FunctionCall.Args))
		}
		return ir.ContentPart{
			Type: ir.ContentTypeToolCall,
			ToolCall: &ir.ToolCall{
				ID:               p.FunctionCall.ID,
				CallID:           p.FunctionCall.ID,
				Name:             p.FunctionCall.Name,
				Arguments:        args,
				ThoughtSignature: p.ThoughtSignature,
			},
		}
	}
	if p.FunctionResponse != nil {
		text := unwrapFunctionResponse(p.FunctionResponse.Response)
		content := make([]ir.ContentPart, 0, 1+len(p.FunctionResponse.Parts))
		if text != "" || len(p.FunctionResponse.Parts) == 0 {
			content = append(content, ir.TextPart(text))
		}
		for _, fp := range p.FunctionResponse.Parts {
			if fp.InlineData != nil {
				content = append(content, ir.ContentPart{
					Type: mimeToContentType(fp.InlineData.MIMEType),
					Media: &ir.MediaSource{
						Type:      ir.MediaSourceBase64,
						MediaType: fp.InlineData.MIMEType,
						Data:      fp.InlineData.Data,
						Filename:  fp.InlineData.DisplayName,
					},
				})
			} else if fp.FileData != nil {
				content = append(content, ir.ContentPart{
					Type: mimeToContentType(fp.FileData.MIMEType),
					Media: &ir.MediaSource{
						Type:      ir.MediaSourceFileURI,
						MediaType: fp.FileData.MIMEType,
						FileURI:   fp.FileData.FileURI,
						Filename:  fp.FileData.DisplayName,
					},
				})
			}
		}
		return ir.ContentPart{
			Type: ir.ContentTypeToolResult,
			ToolResult: &ir.ToolResult{
				ToolCallID: p.FunctionResponse.ID,
				Name:       p.FunctionResponse.Name,
				Content:    content,
			},
		}
	}
	if p.InlineData != nil {
		ct := mimeToContentType(p.InlineData.MIMEType)
		ms := &ir.MediaSource{
			Type:      ir.MediaSourceBase64,
			MediaType: p.InlineData.MIMEType,
			Data:      p.InlineData.Data,
			Filename:  p.InlineData.DisplayName,
		}
		if ct == ir.ContentTypeAudio {
			ms.Format = ir.MIMEToAudioFormat(p.InlineData.MIMEType)
		}
		applyPartMetadataToIR(ms, p.VideoMetadata, p.DocumentMetadata)
		return ir.ContentPart{Type: ct, Media: ms}
	}
	if p.FileData != nil {
		ct := mimeToContentType(p.FileData.MIMEType)
		ms := &ir.MediaSource{
			Type:      ir.MediaSourceFileURI,
			MediaType: p.FileData.MIMEType,
			FileURI:   p.FileData.FileURI,
			Filename:  p.FileData.DisplayName,
		}
		if ct == ir.ContentTypeAudio {
			ms.Format = ir.MIMEToAudioFormat(p.FileData.MIMEType)
		}
		applyPartMetadataToIR(ms, p.VideoMetadata, p.DocumentMetadata)
		return ir.ContentPart{Type: ct, Media: ms}
	}
	if p.ExecutableCode != nil {
		return ir.ContentPart{
			Type: ir.ContentTypeCodeExecution,
			CodeExecution: &ir.CodeExecution{
				Language: p.ExecutableCode.Language,
				Code:     p.ExecutableCode.Code,
			},
		}
	}
	if p.CodeExecutionResult != nil {
		return ir.ContentPart{
			Type: ir.ContentTypeCodeResult,
			CodeExecutionResult: &ir.CodeExecutionResult{
				Outcome: p.CodeExecutionResult.Outcome,
				Output:  p.CodeExecutionResult.Output,
			},
		}
	}
	return ir.ContentPart{
		Type:             ir.ContentTypeText,
		Text:             p.Text,
		ThoughtSignature: p.ThoughtSignature,
	}
}

func encodeParts(parts []ir.ContentPart, callNames map[string]string, c *protocol.ConvertContext) ([]Part, error) {
	out := make([]Part, 0, len(parts))
	for _, p := range parts {
		switch p.Type {
		case ir.ContentTypeText, ir.ContentTypeRefusal:
			out = append(out, Part{
				Text:             p.Text,
				ThoughtSignature: p.ThoughtSignature,
			})
		case ir.ContentTypeThinking:
			if p.Thinking != nil {
				text := p.Thinking.Text
				if text == "" && len(p.Thinking.Summary) > 0 {
					text = strings.Join(p.Thinking.Summary, "\n")
				}
				if text != "" || p.Thinking.Signature != "" {
					out = append(out, Part{
						Text:             text,
						Thought:          true,
						ThoughtSignature: p.Thinking.Signature,
					})
				}
			}
		case ir.ContentTypeImage, ir.ContentTypeAudio, ir.ContentTypeVideo, ir.ContentTypeFile:
			if p.Media != nil {
				part, ok, err := encodeMediaPart(p.Type, p.Media, c)
				if err != nil {
					return nil, err
				}
				if ok {
					out = append(out, part)
				}
			}
		case ir.ContentTypeToolCall:
			if p.ToolCall != nil {
				var ts *ir.ToolSessionState
				if c.Options != nil {
					ts = c.Options.ToolState
				}
				name := ts.FlattenToolName(p.ToolCall.Namespace, p.ToolCall.Name)
				id := p.ToolCall.CallID
				if id == "" {
					id = p.ToolCall.ID
				}
				args := normalizeJSONObject(p.ToolCall.Arguments)
				out = append(out, Part{
					ThoughtSignature: p.ToolCall.ThoughtSignature,
					FunctionCall: &FunctionCall{
						ID:   id,
						Name: name,
						Args: args,
					},
				})
			}
		case ir.ContentTypeToolResult:
			if p.ToolResult != nil {
				name := p.ToolResult.Name
				if name == "" && callNames != nil {
					name = callNames[p.ToolResult.ToolCallID]
				}
				if name == "" {
					name = "function"
				}
				frParts, err := encodeToolResultMediaParts(p.ToolResult.Content, c)
				if err != nil {
					return nil, err
				}
				out = append(out, Part{
					FunctionResponse: &FunctionResponse{
						ID:       p.ToolResult.ToolCallID,
						Name:     name,
						Response: wrapFunctionResponse(p.ToolResult),
						Parts:    frParts,
					},
				})
			}
		case ir.ContentTypeCodeExecution:
			if p.CodeExecution != nil {
				out = append(out, Part{
					ExecutableCode: &ExecutableCode{
						Language: p.CodeExecution.Language,
						Code:     p.CodeExecution.Code,
					},
				})
			}
		case ir.ContentTypeCodeResult:
			if p.CodeExecutionResult != nil {
				out = append(out, Part{
					CodeExecutionResult: &CodeExecutionResult{
						Outcome: p.CodeExecutionResult.Outcome,
						Output:  p.CodeExecutionResult.Output,
					},
				})
			}
		default:
			c.AddDiagnostic(ir.SeverityWarning, "unsupported_content_part", "contents.parts", "Gemini skipped unsupported part type %q", p.Type)
		}
	}
	return out, nil
}

func applyPartMetadataToIR(ms *ir.MediaSource, vm *VideoMetadata, dm *DocumentMetadata) {
	if vm != nil {
		ms.VideoStartOffset = vm.StartOffset
		ms.VideoEndOffset = vm.EndOffset
		ms.VideoFPS = vm.FPS
	}
	if dm != nil {
		ms.StartPage = dm.StartPage
		ms.EndPage = dm.EndPage
	}
}

func attachPartMetadataFromIR(p *Part, m *ir.MediaSource) {
	if m.VideoStartOffset != "" || m.VideoEndOffset != "" || m.VideoFPS != nil {
		p.VideoMetadata = &VideoMetadata{
			StartOffset: m.VideoStartOffset,
			EndOffset:   m.VideoEndOffset,
			FPS:         m.VideoFPS,
		}
	}
	if m.StartPage != nil || m.EndPage != nil {
		p.DocumentMetadata = &DocumentMetadata{
			StartPage: m.StartPage,
			EndPage:   m.EndPage,
		}
	}
}

func defaultMIMEForContentType(ct ir.ContentType, m *ir.MediaSource) string {
	if m.MediaType != "" {
		return m.MediaType
	}
	if ct == ir.ContentTypeAudio && m.Format != "" {
		return ir.AudioFormatToMIME(m.Format)
	}
	fallback := "application/octet-stream"
	switch ct {
	case ir.ContentTypeImage:
		fallback = "image/png"
	case ir.ContentTypeAudio:
		fallback = "audio/wav"
	case ir.ContentTypeVideo:
		fallback = "video/mp4"
	case ir.ContentTypeFile:
		fallback = "application/pdf"
	}
	if m.Filename != "" {
		return ir.InferMIMEType(m.Filename, fallback)
	}
	if m.URL != "" {
		return ir.InferMIMEType(m.URL, fallback)
	}
	return fallback
}

func encodeMediaPart(ct ir.ContentType, m *ir.MediaSource, c *protocol.ConvertContext) (Part, bool, error) {
	mt := defaultMIMEForContentType(ct, m)
	var part Part
	switch m.Type {
	case ir.MediaSourceBase64:
		part = Part{InlineData: &Blob{MIMEType: mt, Data: m.Data, DisplayName: m.Filename}}
	case ir.MediaSourcePlainText:
		if m.MediaType == "" {
			mt = "text/plain"
		}
		part = Part{InlineData: &Blob{MIMEType: mt, Data: ir.PlainTextToBase64(m.Data), DisplayName: m.Filename}}
	case ir.MediaSourceFileURI:
		part = Part{FileData: &FileData{MIMEType: mt, FileURI: m.FileURI, DisplayName: m.Filename}}
	case ir.MediaSourceURL:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.URL)
			if err != nil {
				return Part{}, false, fmt.Errorf("gemini: resolve media url %q: %w", m.URL, err)
			}
			resolvedMT := resolved.MediaType
			if resolvedMT == "" {
				resolvedMT = mt
			}
			part = Part{InlineData: &Blob{MIMEType: resolvedMT, Data: resolved.Data, DisplayName: m.Filename}}
		} else {
			part = Part{FileData: &FileData{MIMEType: mt, FileURI: m.URL, DisplayName: m.Filename}}
		}
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_type", "contents.parts", "Gemini cannot directly reference media source type %q", m.Type)
		return Part{}, false, nil
	}
	attachPartMetadataFromIR(&part, m)
	return part, true, nil
}

func encodeToolResultMediaParts(parts []ir.ContentPart, c *protocol.ConvertContext) ([]FunctionResponsePart, error) {
	var out []FunctionResponsePart
	for _, p := range parts {
		switch p.Type {
		case ir.ContentTypeImage, ir.ContentTypeAudio, ir.ContentTypeVideo, ir.ContentTypeFile:
			if p.Media == nil {
				continue
			}
			encoded, ok, err := encodeMediaPart(p.Type, p.Media, c)
			if err != nil {
				return nil, err
			}
			if !ok {
				continue
			}
			out = append(out, FunctionResponsePart{
				InlineData: encoded.InlineData,
				FileData:   encoded.FileData,
			})
		}
	}
	return out, nil
}

func mimeToContentType(mime string) ir.ContentType {
	lower := strings.ToLower(mime)
	switch {
	case strings.HasPrefix(lower, "image/"):
		return ir.ContentTypeImage
	case strings.HasPrefix(lower, "audio/"):
		return ir.ContentTypeAudio
	case strings.HasPrefix(lower, "video/"):
		return ir.ContentTypeVideo
	default:
		return ir.ContentTypeFile
	}
}

func normalizeJSONObject(raw string) json.RawMessage {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return json.RawMessage(`{}`)
	}
	if json.Valid([]byte(trimmed)) && trimmed[0] == '{' {
		return json.RawMessage(trimmed)
	}
	b, err := codec.Marshal(map[string]string{"input": raw})
	if err != nil {
		return json.RawMessage(`{}`)
	}
	return b
}

func wrapFunctionResponse(tr *ir.ToolResult) json.RawMessage {
	var sb strings.Builder
	for _, p := range tr.Content {
		if p.Type == ir.ContentTypeText {
			sb.WriteString(p.Text)
		}
	}
	text := strings.TrimSpace(sb.String())
	if text != "" && json.Valid([]byte(text)) && text[0] == '{' && !tr.IsError {
		return json.RawMessage(text)
	}
	payload := map[string]any{"result": sb.String()}
	if tr.IsError {
		payload = map[string]any{"error": sb.String()}
	}
	b, err := codec.Marshal(payload)
	if err != nil {
		return json.RawMessage(`{}`)
	}
	return b
}

func unwrapFunctionResponse(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return ""
	}
	var obj map[string]any
	if err := codec.Unmarshal(trimmed, &obj); err == nil && len(obj) == 1 {
		if v, ok := obj["result"].(string); ok {
			return v
		}
		if v, ok := obj["output"].(string); ok {
			return v
		}
		if v, ok := obj["content"].(string); ok {
			return v
		}
	}
	return string(trimmed)
}

func isEmptyGenerationConfig(gc *GenerationConfig) bool {
	return len(gc.StopSequences) == 0 &&
		gc.ResponseMIMEType == "" &&
		len(gc.ResponseSchema) == 0 &&
		len(gc.ResponseJSONSchema) == 0 &&
		len(gc.ResponseModalities) == 0 &&
		gc.CandidateCount == nil &&
		gc.MaxOutputTokens == nil &&
		gc.Temperature == nil &&
		gc.TopP == nil &&
		gc.TopK == nil &&
		gc.Seed == nil &&
		gc.PresencePenalty == nil &&
		gc.FrequencyPenalty == nil &&
		gc.ResponseLogprobs == nil &&
		gc.Logprobs == nil &&
		gc.MediaResolution == "" &&
		gc.ThinkingConfig == nil &&
		len(gc.ImageConfig) == 0
}
