package chat

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

// Adapter implements protocol.Adapter for OpenAI Chat Completions.
type Adapter struct{}

func New() *Adapter { return &Adapter{} }

func (a *Adapter) Protocol() ir.Protocol { return ir.ProtocolOpenAIChat }

func (a *Adapter) DecodeRequestBytes(c *protocol.ConvertContext, data []byte) (*ir.Request, error) {
	var req Request
	if err := codec.Unmarshal(data, &req); err != nil {
		return nil, fmt.Errorf("openai/chat: unmarshal request: %w", err)
	}
	return a.DecodeRequest(c, &req)
}

func (a *Adapter) DecodeRequest(c *protocol.ConvertContext, v any) (*ir.Request, error) {
	req, ok := v.(*Request)
	if !ok || req == nil {
		return nil, fmt.Errorf("openai/chat: expected *chat.Request, got %T", v)
	}

	out := &ir.Request{
		SourceProtocol:    ir.ProtocolOpenAIChat,
		Model:             req.Model,
		Temperature:       req.Temperature,
		TopP:              req.TopP,
		CandidateCount:    req.N,
		Stream:            req.Stream,
		PresencePenalty:   req.PresencePenalty,
		FrequencyPenalty:  req.FrequencyPenalty,
		Logprobs:          req.Logprobs,
		TopLogprobs:       req.TopLogprobs,
		Seed:              req.Seed,
		User:              req.User,
		Metadata:          req.Metadata,
		ParallelToolCalls: req.ParallelToolCalls,
		Extensions: ir.RequestExtensions{
			Store:                req.Store,
			ServiceTier:          req.ServiceTier,
			PromptCacheKey:       req.PromptCacheKey,
			PromptCacheRetention: req.PromptCacheRetention,
			SafetyIdentifier:     req.SafetyIdentifier,
			Verbosity:            req.Verbosity,
			LogitBias:            req.LogitBias,
			Prediction:           req.Prediction,
			AudioConfig:          req.Audio,
			Modalities:           req.Modalities,
		},
	}

	// Prefer max_completion_tokens over deprecated max_tokens.
	if req.MaxCompletionTokens != nil {
		v := *req.MaxCompletionTokens
		out.MaxTokens = &v
	} else if req.MaxTokens != nil {
		v := *req.MaxTokens
		out.MaxTokens = &v
	}

	if req.StreamOptions != nil {
		inc := req.StreamOptions.IncludeUsage
		out.StreamIncludeUsage = &inc
	}
	if req.Stop != nil && len(req.Stop.Values) > 0 {
		out.StopSequences = append([]string(nil), req.Stop.Values...)
	}
	if req.ReasoningEffort != "" {
		mode := ir.ReasoningModeEnabled
		if strings.EqualFold(req.ReasoningEffort, "none") {
			mode = ir.ReasoningModeDisabled
		}
		out.Reasoning = &ir.ReasoningConfig{
			Mode:   mode,
			Effort: req.ReasoningEffort,
		}
	}

	// ResponseFormat -> OutputFormat
	if req.ResponseFormat != nil {
		out.OutputFormat = decodeResponseFormat(req.ResponseFormat)
	}

	// Tools & WebSearchOptions
	if len(req.Tools) > 0 {
		out.Tools = make([]ir.Tool, 0, len(req.Tools))
		for _, t := range req.Tools {
			out.Tools = append(out.Tools, decodeTool(t, c))
		}
	}
	if req.WebSearchOptions != nil {
		out.Tools = append(out.Tools, decodeWebSearchOptions(req.WebSearchOptions))
	}
	if len(req.ToolChoice) > 0 {
		tc, err := decodeToolChoice(req.ToolChoice)
		if err != nil {
			c.AddDiagnostic(ir.SeverityWarning, "invalid_tool_choice", "tool_choice", "ignored invalid tool_choice: %v", err)
		} else {
			out.ToolChoice = tc
		}
	}

	// Messages: split leading system/developer turns into ir.Request.System; preserve mid-conversation developer/system turns.
	callNames := make(map[string]string)
	inLeadingSystem := true
	for _, m := range req.Messages {
		role := normalizeRole(m.Role)
		parts := decodeMessageParts(m, c)
		if inLeadingSystem && (role == ir.RoleSystem || role == ir.RoleDeveloper) {
			out.System = append(out.System, parts...)
			continue
		}
		inLeadingSystem = false

		if role == ir.RoleAssistant {
			for _, tc := range m.ToolCalls {
				if tc.Function != nil && tc.ID != "" {
					callNames[tc.ID] = tc.Function.Name
				} else if tc.Custom != nil && tc.ID != "" {
					callNames[tc.ID] = tc.Custom.Name
				}
			}
		}

		if role == ir.RoleTool {
			name := m.Name
			if name == "" {
				name = callNames[m.ToolCallID]
			}
			out.Messages = append(out.Messages, ir.Message{
				Role: ir.RoleTool,
				Name: name,
				Content: []ir.ContentPart{{
					Type: ir.ContentTypeToolResult,
					ToolResult: &ir.ToolResult{
						ToolCallID: m.ToolCallID,
						Name:       name,
						Content:    parts,
					},
				}},
			})
			continue
		}

		out.Messages = append(out.Messages, ir.Message{
			Role:    role,
			Name:    m.Name,
			Content: parts,
		})
	}

	if c.Options != nil && c.Options.ToolState != nil && len(callNames) > 0 {
		if c.Options.ToolState.CallIDNames == nil {
			c.Options.ToolState.CallIDNames = make(map[string]string, len(callNames))
		}
		for k, v := range callNames {
			c.Options.ToolState.CallIDNames[k] = v
		}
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
		return nil, fmt.Errorf("openai/chat: nil ir.Request")
	}

	out := &Request{
		Model:                req.Model,
		Temperature:          req.Temperature,
		TopP:                 req.TopP,
		N:                    req.CandidateCount,
		Stream:               req.Stream,
		PresencePenalty:      req.PresencePenalty,
		FrequencyPenalty:     req.FrequencyPenalty,
		Logprobs:             req.Logprobs,
		TopLogprobs:          req.TopLogprobs,
		Seed:                 req.Seed,
		User:                 req.User,
		Metadata:             req.Metadata,
		ParallelToolCalls:    req.ParallelToolCalls,
		Store:                req.Extensions.Store,
		ServiceTier:          req.Extensions.ServiceTier,
		PromptCacheKey:       req.Extensions.PromptCacheKey,
		PromptCacheRetention: req.Extensions.PromptCacheRetention,
		SafetyIdentifier:     req.Extensions.SafetyIdentifier,
		Verbosity:            req.Extensions.Verbosity,
		LogitBias:            req.Extensions.LogitBias,
		Prediction:           req.Extensions.Prediction,
		Audio:                req.Extensions.AudioConfig,
		Modalities:           req.Extensions.Modalities,
	}

	if req.MaxTokens != nil {
		v := *req.MaxTokens
		out.MaxCompletionTokens = &v
	}
	if req.Stream && req.StreamIncludeUsage != nil && *req.StreamIncludeUsage {
		out.StreamOptions = &StreamOptions{IncludeUsage: true}
	}
	if len(req.StopSequences) > 0 {
		out.Stop = &Stop{Values: append([]string(nil), req.StopSequences...)}
	}
	if req.TopK != nil {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_top_k", "top_k", "OpenAI Chat Completions does not support top_k; omitted")
	}
	if req.Reasoning != nil {
		if req.Reasoning.Effort != "" {
			out.ReasoningEffort = req.Reasoning.Effort
		} else if req.Reasoning.Mode == ir.ReasoningModeDisabled {
			out.ReasoningEffort = "none"
		} else if req.Reasoning.BudgetTokens != nil {
			out.ReasoningEffort = budgetToEffort(*req.Reasoning.BudgetTokens)
			c.AddDiagnostic(ir.SeverityInfo, "reasoning_budget_mapped", "reasoning_effort", "mapped thinking budget %d to reasoning_effort=%q", *req.Reasoning.BudgetTokens, out.ReasoningEffort)
		}
	}
	if req.OutputFormat != nil {
		out.ResponseFormat = encodeResponseFormat(req.OutputFormat)
	}

	// Tools
	for _, t := range req.Tools {
		switch t.Kind {
		case ir.ToolKindFunction:
			var ts *ir.ToolSessionState
			if c.Options != nil {
				ts = c.Options.ToolState
			}
			name := ts.FlattenToolName(t.Namespace, t.Name)
			out.Tools = append(out.Tools, Tool{
				Type: "function",
				Function: &FunctionDef{
					Name:        name,
					Description: t.Description,
					Parameters:  t.Parameters,
					Strict:      t.Strict,
				},
			})
		case ir.ToolKindCustom:
			var ts *ir.ToolSessionState
			if c.Options != nil {
				ts = c.Options.ToolState
			}
			name := ts.FlattenToolName(t.Namespace, t.Name)
			out.Tools = append(out.Tools, Tool{
				Type: "custom",
				Custom: &CustomDef{
					Name:        name,
					Description: t.Description,
					Format:      t.CustomFormat,
				},
			})
		case ir.ToolKindWebSearch:
			out.WebSearchOptions = encodeWebSearchOptions(t.WebSearch)
		default:
			c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "OpenAI Chat Completions does not support hosted tool %q (%s); omitted", t.Kind, t.ProviderType)
		}
	}

	if req.ToolChoice != nil {
		raw, err := encodeToolChoice(req.ToolChoice)
		if err != nil {
			return nil, err
		}
		out.ToolChoice = raw
		if req.ToolChoice.DisableParallelToolUse != nil && out.ParallelToolCalls == nil {
			parallel := !*req.ToolChoice.DisableParallelToolUse
			out.ParallelToolCalls = &parallel
		}
	}

	// System message
	if len(req.System) > 0 {
		sysMsg, err := encodePartsAsMessage("system", "", req.System, c)
		if err != nil {
			return nil, err
		}
		out.Messages = append(out.Messages, sysMsg)
	}

	// Conversation messages
	for _, m := range req.Messages {
		msgs, err := encodeIRMessage(m, c)
		if err != nil {
			return nil, err
		}
		out.Messages = append(out.Messages, msgs...)
	}

	// Report Gemini/Anthropic-only extensions that have no Chat Completions equivalent.
	if len(req.Extensions.SafetySettings) > 0 {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_safety_settings", "safetySettings", "OpenAI Chat Completions does not support Gemini safetySettings; omitted")
	}
	if req.Extensions.CachedContent != "" {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_cached_content", "cachedContent", "OpenAI Chat Completions does not support Gemini cachedContent; omitted")
	}

	return out, nil
}

func normalizeRole(role string) ir.Role {
	switch strings.ToLower(role) {
	case "system":
		return ir.RoleSystem
	case "developer":
		return ir.RoleDeveloper
	case "assistant":
		return ir.RoleAssistant
	case "tool", "function":
		return ir.RoleTool
	default:
		return ir.RoleUser
	}
}

func decodeMessageParts(m Message, c *protocol.ConvertContext) []ir.ContentPart {
	var parts []ir.ContentPart

	if m.ReasoningContent != "" {
		parts = append(parts, ir.ContentPart{
			Type:     ir.ContentTypeThinking,
			Thinking: &ir.ThinkingBlock{Text: m.ReasoningContent},
		})
	}

	if m.Content.Text != nil {
		part := ir.ContentPart{
			Type:      ir.ContentTypeText,
			Text:      *m.Content.Text,
			Citations: decodeAnnotations(m.Annotations),
		}
		parts = append(parts, part)
	} else {
		for _, p := range m.Content.Parts {
			switch p.Type {
			case "text":
				parts = append(parts, ir.ContentPart{
					Type:      ir.ContentTypeText,
					Text:      p.Text,
					Citations: decodeAnnotations(m.Annotations),
				})
			case "refusal":
				parts = append(parts, ir.ContentPart{
					Type: ir.ContentTypeRefusal,
					Text: p.Refusal,
				})
			case "image_url":
				if p.ImageURL != nil {
					parts = append(parts, ir.ContentPart{
						Type:  ir.ContentTypeImage,
						Media: parseMediaURL(p.ImageURL.URL, p.ImageURL.Detail, "image/png"),
					})
				}
			case "video_url":
				if p.VideoURL != nil {
					parts = append(parts, ir.ContentPart{
						Type:  ir.ContentTypeVideo,
						Media: parseMediaURL(p.VideoURL.URL, "", "video/mp4"),
					})
				}
			case "input_audio":
				if p.InputAudio != nil {
					parts = append(parts, ir.ContentPart{
						Type: ir.ContentTypeAudio,
						Media: &ir.MediaSource{
							Type:      ir.MediaSourceBase64,
							Data:      p.InputAudio.Data,
							Format:    p.InputAudio.Format,
							MediaType: ir.AudioFormatToMIME(p.InputAudio.Format),
						},
					})
				}
			case "file":
				if p.File != nil {
					parts = append(parts, ir.ContentPart{
						Type:  ir.ContentTypeFile,
						Media: parseFilePart(p.File),
					})
				}
			default:
				c.AddDiagnostic(ir.SeverityWarning, "unknown_content_part", "messages.content", "skipped unknown Chat content part type %q", p.Type)
			}
		}
	}

	if m.Audio != nil && (m.Audio.Data != "" || m.Audio.Transcript != "" || m.Audio.ID != "") {
		parts = append(parts, ir.ContentPart{
			Type: ir.ContentTypeAudio,
			Media: &ir.MediaSource{
				Type:            ir.MediaSourceBase64,
				MediaType:       "audio/wav",
				Format:          "wav",
				Data:            m.Audio.Data,
				AudioID:         m.Audio.ID,
				AudioTranscript: m.Audio.Transcript,
				AudioExpiresAt:  m.Audio.ExpiresAt,
			},
		})
	}

	if m.Refusal != nil && *m.Refusal != "" {
		parts = append(parts, ir.ContentPart{
			Type: ir.ContentTypeRefusal,
			Text: *m.Refusal,
		})
	}

	for _, tc := range m.ToolCalls {
		if tc.Custom != nil {
			parts = append(parts, ir.ContentPart{
				Type: ir.ContentTypeToolCall,
				ToolCall: &ir.ToolCall{
					ID:        tc.ID,
					CallID:    tc.ID,
					Name:      tc.Custom.Name,
					Arguments: tc.Custom.Input,
					IsCustom:  true,
				},
			})
		} else if tc.Function != nil {
			parts = append(parts, ir.ContentPart{
				Type: ir.ContentTypeToolCall,
				ToolCall: &ir.ToolCall{
					ID:        tc.ID,
					CallID:    tc.ID,
					Name:      tc.Function.Name,
					Arguments: tc.Function.Arguments,
				},
			})
		}
	}

	return parts
}

func encodeIRMessage(m ir.Message, c *protocol.ConvertContext) ([]Message, error) {
	// If a user message contains tool_result blocks (as in Anthropic/Gemini), split them into role="tool" messages
	// plus an optional user message for any remaining non-tool parts.
	var toolResults []ir.ContentPart
	var nonToolParts []ir.ContentPart
	for _, p := range m.Content {
		if p.Type == ir.ContentTypeToolResult && p.ToolResult != nil {
			toolResults = append(toolResults, p)
		} else {
			nonToolParts = append(nonToolParts, p)
		}
	}

	var msgs []Message
	for _, tr := range toolResults {
		content, err := encodeToolResultContent(tr.ToolResult.Content, c)
		if err != nil {
			return nil, err
		}
		msgs = append(msgs, Message{
			Role:       "tool",
			ToolCallID: tr.ToolResult.ToolCallID,
			Name:       tr.ToolResult.Name,
			Content:    content,
		})
	}

	if len(nonToolParts) > 0 || len(toolResults) == 0 {
		role := string(m.Role)
		if role == "" {
			role = "user"
		}
		msg, err := encodePartsAsMessage(role, m.Name, nonToolParts, c)
		if err != nil {
			return nil, err
		}
		msgs = append(msgs, msg)
	}
	return msgs, nil
}

func encodePartsAsMessage(role, name string, parts []ir.ContentPart, c *protocol.ConvertContext) (Message, error) {
	msg := Message{
		Role: role,
		Name: name,
	}

	var textOnly strings.Builder
	var structured []ContentPart
	hasNonText := false
	var reasoning strings.Builder

	for _, p := range parts {
		switch p.Type {
		case ir.ContentTypeText:
			textOnly.WriteString(p.Text)
			structured = append(structured, ContentPart{Type: "text", Text: p.Text})
			if len(p.Citations) > 0 {
				msg.Annotations = append(msg.Annotations, encodeAnnotations(p.Citations)...)
			}
		case ir.ContentTypeThinking:
			if p.Thinking != nil {
				if p.Thinking.Text != "" {
					reasoning.WriteString(p.Thinking.Text)
				} else if len(p.Thinking.Summary) > 0 {
					reasoning.WriteString(strings.Join(p.Thinking.Summary, "\n"))
				}
			}
		case ir.ContentTypeRedactedThinking:
			c.AddDiagnostic(ir.SeverityWarning, "redacted_thinking_omitted", "messages", "OpenAI Chat Completions cannot represent redacted thinking blocks; omitted")
		case ir.ContentTypeRefusal:
			ref := p.Text
			msg.Refusal = &ref
		case ir.ContentTypeImage:
			if p.Media != nil {
				imgURL, ok, err := formatImageURL(p.Media, c)
				if err != nil {
					return Message{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type:     "image_url",
						ImageURL: imgURL,
					})
				}
			}
		case ir.ContentTypeVideo:
			if p.Media != nil {
				vidURL, ok, err := formatVideoURL(p.Media, c)
				if err != nil {
					return Message{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type:     "video_url",
						VideoURL: vidURL,
					})
				}
			}
		case ir.ContentTypeAudio:
			if p.Media != nil {
				if role == "assistant" {
					msg.Audio = &AudioOutput{
						ID:         p.Media.AudioID,
						Data:       p.Media.Data,
						ExpiresAt:  p.Media.AudioExpiresAt,
						Transcript: p.Media.AudioTranscript,
					}
					continue
				}
				ia, ok, err := formatInputAudio(p.Media, c)
				if err != nil {
					return Message{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type:       "input_audio",
						InputAudio: ia,
					})
				}
			}
		case ir.ContentTypeFile:
			if p.Media != nil {
				fp, ok, err := formatFilePart(p.Media, c)
				if err != nil {
					return Message{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type: "file",
						File: fp,
					})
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
				if p.ToolCall.IsCustom {
					msg.ToolCalls = append(msg.ToolCalls, ToolCall{
						ID:   id,
						Type: "custom",
						Custom: &CustomCallBody{
							Name:  name,
							Input: p.ToolCall.Arguments,
						},
					})
				} else {
					args := p.ToolCall.Arguments
					if args == "" {
						args = "{}"
					}
					msg.ToolCalls = append(msg.ToolCalls, ToolCall{
						ID:   id,
						Type: "function",
						Function: &FunctionCallBody{
							Name:      name,
							Arguments: args,
						},
					})
				}
			}
		default:
			c.AddDiagnostic(ir.SeverityWarning, "unsupported_content_part", "messages", "OpenAI Chat Completions skipped unsupported part type %q", p.Type)
		}
	}

	if reasoning.Len() > 0 {
		msg.ReasoningContent = reasoning.String()
	}

	if hasNonText {
		msg.Content = PartsContent(structured)
	} else if textOnly.Len() > 0 || (len(msg.ToolCalls) == 0 && msg.Audio == nil) {
		msg.Content = StringContent(textOnly.String())
	}

	return msg, nil
}

func encodeToolResultContent(parts []ir.ContentPart, c *protocol.ConvertContext) (MessageContent, error) {
	if len(parts) == 0 {
		return StringContent(""), nil
	}
	var sb strings.Builder
	var structured []ContentPart
	hasNonText := false
	for _, p := range parts {
		switch p.Type {
		case ir.ContentTypeText:
			sb.WriteString(p.Text)
			structured = append(structured, ContentPart{Type: "text", Text: p.Text})
		case ir.ContentTypeImage:
			if p.Media != nil {
				imgURL, ok, err := formatImageURL(p.Media, c)
				if err != nil {
					return MessageContent{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type:     "image_url",
						ImageURL: imgURL,
					})
				}
			}
		case ir.ContentTypeAudio:
			if p.Media != nil {
				ia, ok, err := formatInputAudio(p.Media, c)
				if err != nil {
					return MessageContent{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type:       "input_audio",
						InputAudio: ia,
					})
				}
			}
		case ir.ContentTypeFile:
			if p.Media != nil {
				fp, ok, err := formatFilePart(p.Media, c)
				if err != nil {
					return MessageContent{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ContentPart{
						Type: "file",
						File: fp,
					})
				}
			}
		default:
			c.AddDiagnostic(ir.SeverityWarning, "tool_result_part_omitted", "messages.tool_result", "Chat tool result skipped unsupported part %q", p.Type)
		}
	}
	if hasNonText {
		return PartsContent(structured), nil
	}
	return StringContent(sb.String()), nil
}

func parseMediaURL(rawURL, detail, fallbackMIME string) *ir.MediaSource {
	if mt, payload, isB64, ok := ir.ParseDataURI(rawURL); ok {
		if isB64 {
			return &ir.MediaSource{
				Type:      ir.MediaSourceBase64,
				MediaType: mt,
				Data:      payload,
				Detail:    detail,
			}
		}
		return &ir.MediaSource{
			Type:      ir.MediaSourcePlainText,
			MediaType: mt,
			Data:      payload,
			Detail:    detail,
		}
	}
	return &ir.MediaSource{
		Type:      ir.MediaSourceURL,
		URL:       rawURL,
		MediaType: ir.InferMIMEType(rawURL, fallbackMIME),
		Detail:    detail,
	}
}

func formatImageURL(m *ir.MediaSource, c *protocol.ConvertContext) (*ImageURL, bool, error) {
	switch m.Type {
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = "image/png"
		}
		return &ImageURL{URL: ir.FormatDataURI(mt, m.Data), Detail: m.Detail}, true, nil
	case ir.MediaSourceURL:
		return &ImageURL{URL: m.URL, Detail: m.Detail}, true, nil
	case ir.MediaSourceFileURI:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.FileURI)
			if err != nil {
				return nil, false, fmt.Errorf("openai/chat: resolve image uri %q: %w", m.FileURI, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = m.MediaType
			}
			return &ImageURL{URL: ir.FormatDataURI(mt, resolved.Data), Detail: m.Detail}, true, nil
		}
		return &ImageURL{URL: m.FileURI, Detail: m.Detail}, true, nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_source", "messages.content.image_url", "OpenAI Chat Completions image_url does not support source type %q", m.Type)
		return nil, false, nil
	}
}

func formatVideoURL(m *ir.MediaSource, c *protocol.ConvertContext) (*VideoURL, bool, error) {
	switch m.Type {
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = "video/mp4"
		}
		return &VideoURL{URL: ir.FormatDataURI(mt, m.Data)}, true, nil
	case ir.MediaSourceURL:
		return &VideoURL{URL: m.URL}, true, nil
	case ir.MediaSourceFileURI:
		return &VideoURL{URL: m.FileURI}, true, nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_source", "messages.content.video_url", "OpenAI Chat Completions video_url does not support source type %q", m.Type)
		return nil, false, nil
	}
}

func formatInputAudio(m *ir.MediaSource, c *protocol.ConvertContext) (*InputAudio, bool, error) {
	format := m.Format
	if format == "" {
		format = ir.MIMEToAudioFormat(m.MediaType)
	}
	switch m.Type {
	case ir.MediaSourceBase64:
		return &InputAudio{Data: m.Data, Format: format}, true, nil
	case ir.MediaSourceURL, ir.MediaSourceFileURI:
		u := m.URL
		if u == "" {
			u = m.FileURI
		}
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, u)
			if err != nil {
				return nil, false, fmt.Errorf("openai/chat: resolve audio url %q: %w", u, err)
			}
			if resolved.MediaType != "" {
				format = ir.MIMEToAudioFormat(resolved.MediaType)
			}
			return &InputAudio{Data: resolved.Data, Format: format}, true, nil
		}
		c.AddDiagnostic(ir.SeverityError, "media_resolver_required", "messages.content.input_audio", "OpenAI Chat input_audio requires base64 data; register Options.MediaResolver to resolve %q", u)
		return nil, false, nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_source", "messages.content.input_audio", "OpenAI Chat input_audio does not support source type %q", m.Type)
		return nil, false, nil
	}
}

func parseFilePart(f *FilePart) *ir.MediaSource {
	if f.FileID != "" {
		return &ir.MediaSource{
			Type:      ir.MediaSourceFileID,
			FileID:    f.FileID,
			Filename:  f.Filename,
			MediaType: ir.InferMIMEType(f.Filename, ""),
		}
	}
	if f.FileURL != "" {
		return &ir.MediaSource{
			Type:      ir.MediaSourceURL,
			URL:       f.FileURL,
			Filename:  f.Filename,
			MediaType: ir.InferMIMEType(f.Filename, ir.InferMIMEType(f.FileURL, "application/pdf")),
		}
	}
	if mt, payload, isB64, ok := ir.ParseDataURI(f.FileData); ok {
		if isB64 {
			return &ir.MediaSource{
				Type:      ir.MediaSourceBase64,
				MediaType: mt,
				Data:      payload,
				Filename:  f.Filename,
			}
		}
		return &ir.MediaSource{
			Type:      ir.MediaSourcePlainText,
			MediaType: mt,
			Data:      payload,
			Filename:  f.Filename,
		}
	}
	return &ir.MediaSource{
		Type:      ir.MediaSourceBase64,
		MediaType: ir.InferMIMEType(f.Filename, "application/pdf"),
		Data:      f.FileData,
		Filename:  f.Filename,
	}
}

func formatFilePart(m *ir.MediaSource, c *protocol.ConvertContext) (*FilePart, bool, error) {
	switch m.Type {
	case ir.MediaSourceFileID:
		return &FilePart{FileID: m.FileID, Filename: m.Filename}, true, nil
	case ir.MediaSourcePlainText:
		mt := m.MediaType
		if mt == "" {
			mt = "text/plain"
		}
		return &FilePart{
			FileData: ir.FormatDataURI(mt, ir.PlainTextToBase64(m.Data)),
			Filename: m.Filename,
		}, true, nil
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = ir.InferMIMEType(m.Filename, "application/pdf")
		}
		return &FilePart{
			FileData: ir.FormatDataURI(mt, m.Data),
			Filename: m.Filename,
		}, true, nil
	case ir.MediaSourceURL, ir.MediaSourceFileURI:
		u := m.URL
		if u == "" {
			u = m.FileURI
		}
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, u)
			if err != nil {
				return nil, false, fmt.Errorf("openai/chat: resolve file url %q: %w", u, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = ir.InferMIMEType(m.Filename, "application/pdf")
			}
			return &FilePart{
				FileData: ir.FormatDataURI(mt, resolved.Data),
				Filename: m.Filename,
			}, true, nil
		}
		return &FilePart{FileURL: u, Filename: m.Filename}, true, nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_source", "messages.content.file", "OpenAI Chat file does not support source type %q", m.Type)
		return nil, false, nil
	}
}

func decodeResponseFormat(rf *ResponseFormat) *ir.OutputFormat {
	out := &ir.OutputFormat{}
	switch rf.Type {
	case "json_object":
		out.Type = ir.OutputFormatJSONObject
		out.MIMEType = "application/json"
	case "json_schema":
		out.Type = ir.OutputFormatJSONSchema
		out.MIMEType = "application/json"
		if rf.JSONSchema != nil {
			out.Name = rf.JSONSchema.Name
			out.Description = rf.JSONSchema.Description
			out.Schema = rf.JSONSchema.Schema
			out.Strict = rf.JSONSchema.Strict
		}
	default:
		out.Type = ir.OutputFormatText
	}
	return out
}

func encodeResponseFormat(of *ir.OutputFormat) *ResponseFormat {
	switch of.Type {
	case ir.OutputFormatJSONObject:
		return &ResponseFormat{Type: "json_object"}
	case ir.OutputFormatJSONSchema:
		name := of.Name
		if name == "" {
			name = "response"
		}
		return &ResponseFormat{
			Type: "json_schema",
			JSONSchema: &JSONSchema{
				Name:        name,
				Description: of.Description,
				Schema:      of.Schema,
				Strict:      of.Strict,
			},
		}
	default:
		return &ResponseFormat{Type: "text"}
	}
}

func decodeTool(t Tool, c *protocol.ConvertContext) ir.Tool {
	if t.Type == "custom" && t.Custom != nil {
		if c.Options != nil && c.Options.ToolState != nil {
			c.Options.ToolState.RegisterCustomTool(t.Custom.Name)
		}
		return ir.Tool{
			Kind:         ir.ToolKindCustom,
			Name:         t.Custom.Name,
			Description:  t.Custom.Description,
			CustomFormat: t.Custom.Format,
		}
	}
	if t.Function != nil {
		return ir.Tool{
			Kind:        ir.ToolKindFunction,
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Parameters:  t.Function.Parameters,
			Strict:      t.Function.Strict,
		}
	}
	return ir.Tool{Kind: ir.ToolKindProviderRaw, ProviderType: t.Type}
}

func decodeWebSearchOptions(w *WebSearchOptions) ir.Tool {
	cfg := &ir.WebSearchConfig{
		SearchContextSize: w.SearchContextSize,
	}
	if w.UserLocation != nil && w.UserLocation.Approximate != nil {
		a := w.UserLocation.Approximate
		cfg.UserLocation = &ir.WebSearchLocation{
			Type:     w.UserLocation.Type,
			Country:  a.Country,
			Region:   a.Region,
			City:     a.City,
			Timezone: a.Timezone,
		}
	}
	return ir.Tool{
		Kind:      ir.ToolKindWebSearch,
		WebSearch: cfg,
	}
}

func encodeWebSearchOptions(cfg *ir.WebSearchConfig) *WebSearchOptions {
	out := &WebSearchOptions{}
	if cfg == nil {
		return out
	}
	out.SearchContextSize = cfg.SearchContextSize
	if cfg.UserLocation != nil {
		locType := cfg.UserLocation.Type
		if locType == "" {
			locType = "approximate"
		}
		out.UserLocation = &WebSearchLocation{
			Type: locType,
			Approximate: &WebSearchApproxLocation{
				Country:  cfg.UserLocation.Country,
				Region:   cfg.UserLocation.Region,
				City:     cfg.UserLocation.City,
				Timezone: cfg.UserLocation.Timezone,
			},
		}
	}
	return out
}

func decodeToolChoice(raw json.RawMessage) (*ir.ToolChoice, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	if trimmed[0] == '"' {
		var mode string
		if err := codec.Unmarshal(trimmed, &mode); err != nil {
			return nil, err
		}
		switch mode {
		case "auto":
			return &ir.ToolChoice{Mode: ir.ToolChoiceAuto}, nil
		case "none":
			return &ir.ToolChoice{Mode: ir.ToolChoiceNone}, nil
		case "required":
			return &ir.ToolChoice{Mode: ir.ToolChoiceRequired}, nil
		default:
			return &ir.ToolChoice{Mode: ir.ToolChoiceAuto}, nil
		}
	}
	var obj struct {
		Type     string `json:"type"`
		Function *struct {
			Name string `json:"name"`
		} `json:"function"`
		Custom *struct {
			Name string `json:"name"`
		} `json:"custom"`
		AllowedTools *struct {
			Mode  string `json:"mode"`
			Tools []struct {
				Function *struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tools"`
		} `json:"allowed_tools"`
	}
	if err := codec.Unmarshal(trimmed, &obj); err != nil {
		return nil, err
	}
	if obj.Type == "allowed_tools" && obj.AllowedTools != nil {
		tc := &ir.ToolChoice{Mode: ir.ToolChoiceAuto}
		if obj.AllowedTools.Mode == "required" {
			tc.Mode = ir.ToolChoiceRequired
		}
		for _, t := range obj.AllowedTools.Tools {
			if t.Function != nil && t.Function.Name != "" {
				tc.AllowedToolNames = append(tc.AllowedToolNames, t.Function.Name)
			}
		}
		return tc, nil
	}
	if obj.Function != nil && obj.Function.Name != "" {
		return &ir.ToolChoice{Mode: ir.ToolChoiceTool, ToolName: obj.Function.Name, ToolType: "function"}, nil
	}
	if obj.Custom != nil && obj.Custom.Name != "" {
		return &ir.ToolChoice{Mode: ir.ToolChoiceTool, ToolName: obj.Custom.Name, ToolType: "custom"}, nil
	}
	return nil, nil
}

func encodeToolChoice(tc *ir.ToolChoice) (json.RawMessage, error) {
	switch tc.Mode {
	case ir.ToolChoiceNone:
		return json.RawMessage(`"none"`), nil
	case ir.ToolChoiceRequired:
		return json.RawMessage(`"required"`), nil
	case ir.ToolChoiceTool:
		if tc.ToolType == "custom" {
			b, err := codec.Marshal(map[string]any{
				"type":   "custom",
				"custom": map[string]string{"name": tc.ToolName},
			})
			return b, err
		}
		b, err := codec.Marshal(map[string]any{
			"type":     "function",
			"function": map[string]string{"name": tc.ToolName},
		})
		return b, err
	default:
		return json.RawMessage(`"auto"`), nil
	}
}

func decodeAnnotations(anns []Annotation) []ir.Citation {
	if len(anns) == 0 {
		return nil
	}
	out := make([]ir.Citation, 0, len(anns))
	for _, a := range anns {
		if a.URLCitation != nil {
			start, end := a.URLCitation.StartIndex, a.URLCitation.EndIndex
			out = append(out, ir.Citation{
				Type:       "url_citation",
				URL:        a.URLCitation.URL,
				Title:      a.URLCitation.Title,
				StartIndex: &start,
				EndIndex:   &end,
			})
		}
	}
	return out
}

func encodeAnnotations(cits []ir.Citation) []Annotation {
	if len(cits) == 0 {
		return nil
	}
	out := make([]Annotation, 0, len(cits))
	for _, c := range cits {
		if c.URL == "" {
			continue
		}
		u := &URLCitation{
			URL:   c.URL,
			Title: c.Title,
		}
		if c.StartIndex != nil {
			u.StartIndex = *c.StartIndex
		}
		if c.EndIndex != nil {
			u.EndIndex = *c.EndIndex
		}
		out = append(out, Annotation{
			Type:        "url_citation",
			URLCitation: u,
		})
	}
	return out
}

func budgetToEffort(budget int) string {
	switch {
	case budget <= 0:
		return "none"
	case budget <= 2048:
		return "low"
	case budget <= 8192:
		return "medium"
	default:
		return "high"
	}
}
