package responses

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

// Adapter implements protocol.Adapter for OpenAI Responses API (/v1/responses).
type Adapter struct{}

func New() *Adapter { return &Adapter{} }

func (a *Adapter) Protocol() ir.Protocol { return ir.ProtocolOpenAIResponses }

func (a *Adapter) DecodeRequestBytes(c *protocol.ConvertContext, data []byte) (*ir.Request, error) {
	var req Request
	if err := codec.Unmarshal(data, &req); err != nil {
		return nil, fmt.Errorf("openai/responses: unmarshal request: %w", err)
	}
	return a.DecodeRequest(c, &req)
}

func (a *Adapter) DecodeRequest(c *protocol.ConvertContext, v any) (*ir.Request, error) {
	req, ok := v.(*Request)
	if !ok || req == nil {
		return nil, fmt.Errorf("openai/responses: expected *responses.Request, got %T", v)
	}

	out := &ir.Request{
		SourceProtocol:    ir.ProtocolOpenAIResponses,
		Model:             req.Model,
		MaxTokens:         req.MaxOutputTokens,
		Temperature:       req.Temperature,
		TopP:              req.TopP,
		TopLogprobs:       req.TopLogprobs,
		Stream:            req.Stream,
		User:              req.User,
		Metadata:          req.Metadata,
		ParallelToolCalls: req.ParallelToolCalls,
		Extensions: ir.RequestExtensions{
			Store:                req.Store,
			Background:           req.Background,
			PreviousResponseID:   req.PreviousResponseID,
			Truncation:           req.Truncation,
			Include:              req.Include,
			SafetyIdentifier:     req.SafetyIdentifier,
			ServiceTier:          req.ServiceTier,
			PromptCacheKey:       req.PromptCacheKey,
			PromptCacheRetention: req.PromptCacheRetention,
			MaxToolCalls:         req.MaxToolCalls,
		},
	}

	if req.Instructions != "" {
		out.System = append(out.System, ir.TextPart(req.Instructions))
	}

	if req.Reasoning != nil {
		mode := ir.ReasoningModeEnabled
		if strings.EqualFold(req.Reasoning.Effort, "none") {
			mode = ir.ReasoningModeDisabled
		}
		out.Reasoning = &ir.ReasoningConfig{
			Mode:    mode,
			Effort:  req.Reasoning.Effort,
			Summary: req.Reasoning.Summary,
		}
	}

	if req.Text != nil {
		out.Extensions.Verbosity = req.Text.Verbosity
		if req.Text.Format != nil {
			out.OutputFormat = decodeTextFormat(req.Text.Format)
		}
	}

	// Tools
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, decodeTool(t, c)...)
	}

	// ToolChoice
	if len(req.ToolChoice) > 0 {
		tc, err := decodeToolChoice(req.ToolChoice)
		if err != nil {
			c.AddDiagnostic(ir.SeverityWarning, "invalid_tool_choice", "tool_choice", "ignored invalid tool_choice: %v", err)
		} else {
			out.ToolChoice = tc
		}
	}

	// Input -> Messages
	callNames := make(map[string]string)
	if req.Input.Text != nil {
		out.Messages = append(out.Messages, ir.Message{
			Role:    ir.RoleUser,
			Content: []ir.ContentPart{ir.TextPart(*req.Input.Text)},
		})
	} else {
		for _, item := range req.Input.Items {
			decodeInputItem(item, out, callNames, c)
		}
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
		return nil, fmt.Errorf("openai/responses: nil ir.Request")
	}

	out := &Request{
		Model:                req.Model,
		MaxOutputTokens:      req.MaxTokens,
		Temperature:          req.Temperature,
		TopP:                 req.TopP,
		TopLogprobs:          req.TopLogprobs,
		Stream:               req.Stream,
		Store:                req.Extensions.Store,
		Background:           req.Extensions.Background,
		PreviousResponseID:   req.Extensions.PreviousResponseID,
		Truncation:           req.Extensions.Truncation,
		Include:              req.Extensions.Include,
		Metadata:             req.Metadata,
		User:                 req.User,
		SafetyIdentifier:     req.Extensions.SafetyIdentifier,
		ServiceTier:          req.Extensions.ServiceTier,
		PromptCacheKey:       req.Extensions.PromptCacheKey,
		PromptCacheRetention: req.Extensions.PromptCacheRetention,
		MaxToolCalls:         req.Extensions.MaxToolCalls,
		ParallelToolCalls:    req.ParallelToolCalls,
	}

	if len(req.StopSequences) > 0 {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_stop_sequences", "stop", "OpenAI Responses API does not support stop sequences; omitted")
	}
	if req.TopK != nil {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_top_k", "top_k", "OpenAI Responses API does not support top_k; omitted")
	}
	if req.PresencePenalty != nil || req.FrequencyPenalty != nil {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_penalties", "penalties", "OpenAI Responses API does not support presence/frequency penalties; omitted")
	}

	// System instructions
	if len(req.System) > 0 {
		var sb strings.Builder
		for i, p := range req.System {
			if p.Type == ir.ContentTypeText {
				if i > 0 && sb.Len() > 0 {
					sb.WriteByte('\n')
				}
				sb.WriteString(p.Text)
			}
		}
		out.Instructions = sb.String()
	}

	// Reasoning
	if req.Reasoning != nil {
		rc := &ReasoningConfig{
			Effort:  req.Reasoning.Effort,
			Summary: req.Reasoning.Summary,
		}
		if rc.Effort == "" {
			if req.Reasoning.Mode == ir.ReasoningModeDisabled {
				rc.Effort = "none"
			} else if req.Reasoning.BudgetTokens != nil {
				rc.Effort = budgetToEffort(*req.Reasoning.BudgetTokens)
				c.AddDiagnostic(ir.SeverityInfo, "reasoning_budget_mapped", "reasoning.effort", "mapped thinking budget %d to reasoning.effort=%q", *req.Reasoning.BudgetTokens, rc.Effort)
			}
		}
		if rc.Effort != "" || rc.Summary != "" {
			out.Reasoning = rc
		}
	}

	// Text format & verbosity
	if req.OutputFormat != nil || req.Extensions.Verbosity != "" {
		tc := &TextConfig{Verbosity: req.Extensions.Verbosity}
		if req.OutputFormat != nil {
			tc.Format = encodeTextFormat(req.OutputFormat)
		}
		out.Text = tc
	}

	// Tools
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, encodeTool(t, c)...)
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

	// Messages -> InputItems
	var items []InputItem
	for _, m := range req.Messages {
		encoded, err := encodeIRMessage(m, c)
		if err != nil {
			return nil, err
		}
		items = append(items, encoded...)
	}
	out.Input = Input{Items: items}

	return out, nil
}

func decodeInputItem(item InputItem, out *ir.Request, callNames map[string]string, c *protocol.ConvertContext) {
	switch item.Type {
	case "", "message":
		role := normalizeRole(item.Role)
		parts := decodeItemContent(item.Content, role == ir.RoleAssistant, c)
		if role == ir.RoleSystem && len(out.Messages) == 0 && len(out.System) == 0 {
			out.System = append(out.System, parts...)
			return
		}
		out.Messages = append(out.Messages, ir.Message{
			Role:    role,
			Content: parts,
		})
	case "reasoning":
		tb := &ir.ThinkingBlock{
			ID:               item.ID,
			EncryptedContent: item.EncryptedContent,
		}
		for _, s := range item.Summary {
			if s.Text != "" {
				tb.Summary = append(tb.Summary, s.Text)
			}
		}
		appendToLastAssistantOrNew(out, ir.ContentPart{
			Type:     ir.ContentTypeThinking,
			Thinking: tb,
		})
	case "function_call":
		if item.CallID != "" {
			callNames[item.CallID] = item.Name
		}
		appendToLastAssistantOrNew(out, ir.ContentPart{
			Type: ir.ContentTypeToolCall,
			ToolCall: &ir.ToolCall{
				ID:        item.ID,
				CallID:    item.CallID,
				Name:      item.Name,
				Namespace: item.Namespace,
				Arguments: item.Arguments,
			},
		})
	case "custom_tool_call":
		if item.CallID != "" {
			callNames[item.CallID] = item.Name
		}
		appendToLastAssistantOrNew(out, ir.ContentPart{
			Type: ir.ContentTypeToolCall,
			ToolCall: &ir.ToolCall{
				ID:        item.ID,
				CallID:    item.CallID,
				Name:      item.Name,
				Namespace: item.Namespace,
				Arguments: item.Input,
				IsCustom:  true,
			},
		})
	case "function_call_output", "custom_tool_call_output":
		parts := decodeItemContent(item.Output, false, c)
		name := callNames[item.CallID]
		out.Messages = append(out.Messages, ir.Message{
			Role: ir.RoleTool,
			Name: name,
			Content: []ir.ContentPart{{
				Type: ir.ContentTypeToolResult,
				ToolResult: &ir.ToolResult{
					ToolCallID: item.CallID,
					Name:       name,
					Content:    parts,
					IsCustom:   item.Type == "custom_tool_call_output",
				},
			}},
		})
	default:
		c.AddDiagnostic(ir.SeverityWarning, "unknown_input_item", "input", "skipped unknown Responses input item type %q", item.Type)
	}
}

func appendToLastAssistantOrNew(out *ir.Request, part ir.ContentPart) {
	if n := len(out.Messages); n > 0 && out.Messages[n-1].Role == ir.RoleAssistant {
		out.Messages[n-1].Content = append(out.Messages[n-1].Content, part)
		return
	}
	out.Messages = append(out.Messages, ir.Message{
		Role:    ir.RoleAssistant,
		Content: []ir.ContentPart{part},
	})
}

func decodeItemContent(ic ItemContent, isAssistant bool, c *protocol.ConvertContext) []ir.ContentPart {
	if ic.Text != nil {
		return []ir.ContentPart{ir.TextPart(*ic.Text)}
	}
	parts := make([]ir.ContentPart, 0, len(ic.Parts))
	for _, p := range ic.Parts {
		switch p.Type {
		case "input_text", "output_text", "text":
			parts = append(parts, ir.ContentPart{
				Type:      ir.ContentTypeText,
				Text:      p.Text,
				Citations: decodeAnnotations(p.Annotations),
			})
		case "refusal":
			parts = append(parts, ir.ContentPart{
				Type: ir.ContentTypeRefusal,
				Text: p.Refusal,
			})
		case "input_image":
			parts = append(parts, ir.ContentPart{
				Type:  ir.ContentTypeImage,
				Media: decodeImageItem(p),
			})
		case "input_file":
			parts = append(parts, ir.ContentPart{
				Type:  ir.ContentTypeFile,
				Media: decodeFileItem(p),
			})
		case "input_audio":
			parts = append(parts, ir.ContentPart{
				Type:  ir.ContentTypeAudio,
				Media: decodeAudioItem(p),
			})
		default:
			if !isAssistant || p.Text == "" {
				c.AddDiagnostic(ir.SeverityWarning, "unknown_content_item", "input.content", "skipped unknown Responses content item type %q", p.Type)
			}
		}
	}
	return parts
}

func encodeIRMessage(m ir.Message, c *protocol.ConvertContext) ([]InputItem, error) {
	var items []InputItem
	var msgParts []ContentItem
	isAssistant := m.Role == ir.RoleAssistant

	flushMsg := func() {
		if len(msgParts) == 0 {
			return
		}
		role := string(m.Role)
		if role == "" || role == "tool" {
			role = "user"
		}
		items = append(items, InputItem{
			Type:    "message",
			Role:    role,
			Content: PartsItemContent(msgParts),
		})
		msgParts = nil
	}

	for _, p := range m.Content {
		switch p.Type {
		case ir.ContentTypeText:
			pt := "input_text"
			if isAssistant {
				pt = "output_text"
			}
			msgParts = append(msgParts, ContentItem{
				Type:        pt,
				Text:        p.Text,
				Annotations: encodeAnnotations(p.Citations),
			})
		case ir.ContentTypeRefusal:
			msgParts = append(msgParts, ContentItem{
				Type:    "refusal",
				Refusal: p.Text,
			})
		case ir.ContentTypeImage:
			if p.Media != nil {
				ci, err := encodeImageItem(p.Media, c)
				if err != nil {
					return nil, err
				}
				msgParts = append(msgParts, ci)
			}
		case ir.ContentTypeFile:
			if p.Media != nil {
				ci, err := encodeFileItem(p.Media, c)
				if err != nil {
					return nil, err
				}
				msgParts = append(msgParts, ci)
			}
		case ir.ContentTypeAudio:
			if p.Media != nil {
				ci, ok, err := encodeAudioItem(p.Media, c)
				if err != nil {
					return nil, err
				}
				if ok {
					msgParts = append(msgParts, ci)
				}
			}
		case ir.ContentTypeVideo:
			c.AddDiagnostic(ir.SeverityError, "unsupported_media_type", "input.content", "OpenAI Responses API does not support video inputs natively; omitted")
		case ir.ContentTypeThinking:
			if p.Thinking != nil && (p.Thinking.EncryptedContent != "" || len(p.Thinking.Summary) > 0) {
				flushMsg()
				ri := InputItem{
					Type:             "reasoning",
					ID:               p.Thinking.ID,
					EncryptedContent: p.Thinking.EncryptedContent,
				}
				for _, s := range p.Thinking.Summary {
					ri.Summary = append(ri.Summary, SummaryText{Type: "summary_text", Text: s})
				}
				items = append(items, ri)
			}
		case ir.ContentTypeToolCall:
			if p.ToolCall != nil {
				flushMsg()
				callID := p.ToolCall.CallID
				if callID == "" {
					callID = p.ToolCall.ID
				}
				if p.ToolCall.IsCustom {
					items = append(items, InputItem{
						Type:      "custom_tool_call",
						ID:        p.ToolCall.ID,
						CallID:    callID,
						Name:      p.ToolCall.Name,
						Namespace: p.ToolCall.Namespace,
						Input:     p.ToolCall.Arguments,
					})
				} else {
					args := p.ToolCall.Arguments
					if args == "" {
						args = "{}"
					}
					items = append(items, InputItem{
						Type:      "function_call",
						ID:        p.ToolCall.ID,
						CallID:    callID,
						Name:      p.ToolCall.Name,
						Namespace: p.ToolCall.Namespace,
						Arguments: args,
					})
				}
			}
		case ir.ContentTypeToolResult:
			if p.ToolResult != nil {
				flushMsg()
				itemType := "function_call_output"
				if p.ToolResult.IsCustom {
					itemType = "custom_tool_call_output"
				}
				output, err := encodeToolResultOutput(p.ToolResult.Content, c)
				if err != nil {
					return nil, err
				}
				items = append(items, InputItem{
					Type:   itemType,
					CallID: p.ToolResult.ToolCallID,
					Output: output,
				})
			}
		default:
			c.AddDiagnostic(ir.SeverityWarning, "unsupported_content_part", "input", "Responses skipped unsupported content part %q", p.Type)
		}
	}

	flushMsg()
	return items, nil
}

func encodeToolResultOutput(parts []ir.ContentPart, c *protocol.ConvertContext) (ItemContent, error) {
	if len(parts) == 0 {
		return StringItemContent(""), nil
	}
	var sb strings.Builder
	var structured []ContentItem
	hasNonText := false
	for _, p := range parts {
		switch p.Type {
		case ir.ContentTypeText:
			sb.WriteString(p.Text)
			structured = append(structured, ContentItem{Type: "input_text", Text: p.Text})
		case ir.ContentTypeImage:
			if p.Media != nil {
				ci, err := encodeImageItem(p.Media, c)
				if err != nil {
					return ItemContent{}, err
				}
				hasNonText = true
				structured = append(structured, ci)
			}
		case ir.ContentTypeFile:
			if p.Media != nil {
				ci, err := encodeFileItem(p.Media, c)
				if err != nil {
					return ItemContent{}, err
				}
				hasNonText = true
				structured = append(structured, ci)
			}
		case ir.ContentTypeAudio:
			if p.Media != nil {
				ci, ok, err := encodeAudioItem(p.Media, c)
				if err != nil {
					return ItemContent{}, err
				}
				if ok {
					hasNonText = true
					structured = append(structured, ci)
				}
			}
		}
	}
	if hasNonText {
		return PartsItemContent(structured), nil
	}
	return StringItemContent(sb.String()), nil
}

func decodeImageItem(p ContentItem) *ir.MediaSource {
	if p.FileID != "" {
		return &ir.MediaSource{Type: ir.MediaSourceFileID, FileID: p.FileID, Detail: p.Detail}
	}
	if mt, payload, isB64, ok := ir.ParseDataURI(p.ImageURL); ok {
		if isB64 {
			return &ir.MediaSource{
				Type:      ir.MediaSourceBase64,
				MediaType: mt,
				Data:      payload,
				Detail:    p.Detail,
			}
		}
	}
	return &ir.MediaSource{
		Type:      ir.MediaSourceURL,
		URL:       p.ImageURL,
		MediaType: ir.InferMIMEType(p.ImageURL, "image/png"),
		Detail:    p.Detail,
	}
}

func encodeImageItem(m *ir.MediaSource, c *protocol.ConvertContext) (ContentItem, error) {
	ci := ContentItem{Type: "input_image", Detail: m.Detail}
	switch m.Type {
	case ir.MediaSourceFileID:
		ci.FileID = m.FileID
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = "image/png"
		}
		ci.ImageURL = ir.FormatDataURI(mt, m.Data)
	case ir.MediaSourceFileURI:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.FileURI)
			if err != nil {
				return ContentItem{}, fmt.Errorf("openai/responses: resolve image uri %q: %w", m.FileURI, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = m.MediaType
			}
			ci.ImageURL = ir.FormatDataURI(mt, resolved.Data)
		} else {
			ci.ImageURL = m.FileURI
		}
	default:
		ci.ImageURL = m.URL
	}
	return ci, nil
}

func decodeAudioItem(p ContentItem) *ir.MediaSource {
	if p.FileID != "" {
		ms := &ir.MediaSource{Type: ir.MediaSourceFileID, FileID: p.FileID}
		if p.AudioFormat != nil {
			ms.MediaType = ir.AudioFormatToMIME(p.AudioFormat.Type)
			ms.Format = ir.MIMEToAudioFormat(ms.MediaType)
			ms.SampleRate = p.AudioFormat.SampleRate
		}
		return ms
	}
	if mt, payload, isB64, ok := ir.ParseDataURI(p.AudioURL); ok && isB64 {
		ms := &ir.MediaSource{
			Type:      ir.MediaSourceBase64,
			MediaType: mt,
			Format:    ir.MIMEToAudioFormat(mt),
			Data:      payload,
		}
		if p.AudioFormat != nil {
			ms.SampleRate = p.AudioFormat.SampleRate
			if p.AudioFormat.Type != "" {
				ms.MediaType = ir.AudioFormatToMIME(p.AudioFormat.Type)
				ms.Format = ir.MIMEToAudioFormat(ms.MediaType)
			}
		}
		return ms
	}
	return &ir.MediaSource{
		Type:      ir.MediaSourceURL,
		URL:       p.AudioURL,
		MediaType: ir.InferMIMEType(p.AudioURL, "audio/wav"),
		Format:    ir.MIMEToAudioFormat(ir.InferMIMEType(p.AudioURL, "audio/wav")),
	}
}

func encodeAudioItem(m *ir.MediaSource, c *protocol.ConvertContext) (ContentItem, bool, error) {
	ci := ContentItem{Type: "input_audio"}
	mt := m.MediaType
	if mt == "" && m.Format != "" {
		mt = ir.AudioFormatToMIME(m.Format)
	}
	if mt == "" {
		mt = "audio/wav"
	}
	if m.SampleRate != nil || mt != "" {
		ci.AudioFormat = &AudioFormat{Type: mt, SampleRate: m.SampleRate}
	}

	switch m.Type {
	case ir.MediaSourceFileID:
		ci.FileID = m.FileID
		return ci, true, nil
	case ir.MediaSourceBase64:
		ci.AudioURL = ir.FormatDataURI(mt, m.Data)
		return ci, true, nil
	case ir.MediaSourceURL, ir.MediaSourceFileURI:
		u := m.URL
		if u == "" {
			u = m.FileURI
		}
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, u)
			if err != nil {
				return ContentItem{}, false, fmt.Errorf("openai/responses: resolve audio url %q: %w", u, err)
			}
			if resolved.MediaType != "" {
				mt = resolved.MediaType
				ci.AudioFormat = &AudioFormat{Type: mt, SampleRate: m.SampleRate}
			}
			ci.AudioURL = ir.FormatDataURI(mt, resolved.Data)
			return ci, true, nil
		}
		c.AddDiagnostic(ir.SeverityError, "media_resolver_required", "input.content.input_audio", "OpenAI Responses input_audio requires file_id or base64 data URL; register Options.MediaResolver to resolve %q", u)
		return ContentItem{}, false, nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_media_source", "input.content.input_audio", "OpenAI Responses input_audio does not support source type %q", m.Type)
		return ContentItem{}, false, nil
	}
}

func decodeFileItem(p ContentItem) *ir.MediaSource {
	if p.FileID != "" {
		return &ir.MediaSource{
			Type:      ir.MediaSourceFileID,
			FileID:    p.FileID,
			Filename:  p.Filename,
			MediaType: ir.InferMIMEType(p.Filename, ""),
		}
	}
	if p.FileURL != "" {
		return &ir.MediaSource{
			Type:      ir.MediaSourceURL,
			URL:       p.FileURL,
			Filename:  p.Filename,
			MediaType: ir.InferMIMEType(p.Filename, ir.InferMIMEType(p.FileURL, "application/pdf")),
		}
	}
	if mt, payload, isB64, ok := ir.ParseDataURI(p.FileData); ok {
		if isB64 {
			return &ir.MediaSource{
				Type:      ir.MediaSourceBase64,
				MediaType: mt,
				Data:      payload,
				Filename:  p.Filename,
			}
		}
		return &ir.MediaSource{
			Type:      ir.MediaSourcePlainText,
			MediaType: mt,
			Data:      payload,
			Filename:  p.Filename,
		}
	}
	return &ir.MediaSource{
		Type:      ir.MediaSourceBase64,
		MediaType: ir.InferMIMEType(p.Filename, "application/pdf"),
		Data:      p.FileData,
		Filename:  p.Filename,
	}
}

func encodeFileItem(m *ir.MediaSource, c *protocol.ConvertContext) (ContentItem, error) {
	ci := ContentItem{Type: "input_file", Filename: m.Filename}
	switch m.Type {
	case ir.MediaSourceFileID:
		ci.FileID = m.FileID
	case ir.MediaSourceURL:
		ci.FileURL = m.URL
	case ir.MediaSourceFileURI:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.FileURI)
			if err != nil {
				return ContentItem{}, fmt.Errorf("openai/responses: resolve file uri %q: %w", m.FileURI, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = ir.InferMIMEType(m.Filename, "application/pdf")
			}
			ci.FileData = ir.FormatDataURI(mt, resolved.Data)
		} else {
			ci.FileURL = m.FileURI
		}
	case ir.MediaSourcePlainText:
		mt := m.MediaType
		if mt == "" {
			mt = "text/plain"
		}
		ci.FileData = ir.FormatDataURI(mt, ir.PlainTextToBase64(m.Data))
	default:
		mt := m.MediaType
		if mt == "" {
			mt = ir.InferMIMEType(m.Filename, "application/pdf")
		}
		ci.FileData = ir.FormatDataURI(mt, m.Data)
	}
	return ci, nil
}

func decodeTool(t Tool, c *protocol.ConvertContext) []ir.Tool {
	switch t.Type {
	case "function":
		return []ir.Tool{{
			Kind:        ir.ToolKindFunction,
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.Parameters,
			Strict:      t.Strict,
		}}
	case "custom":
		if c.Options != nil && c.Options.ToolState != nil {
			c.Options.ToolState.RegisterCustomTool(t.Name)
		}
		return []ir.Tool{{
			Kind:         ir.ToolKindCustom,
			Name:         t.Name,
			Description:  t.Description,
			CustomFormat: t.Format,
		}}
	case "namespace":
		var out []ir.Tool
		for _, sub := range t.Tools {
			for _, decoded := range decodeTool(sub, c) {
				decoded.Namespace = t.Name
				out = append(out, decoded)
			}
		}
		return out
	case "web_search", "web_search_preview", "web_search_preview_2025_03_11":
		cfg := &ir.WebSearchConfig{
			SearchContextSize: t.SearchContextSize,
			ToolVersion:       t.Type,
			ExternalWebAccess: t.ExternalWebAccess,
		}
		if t.Filters != nil {
			cfg.AllowedDomains = append([]string(nil), t.Filters.AllowedDomains...)
		}
		if t.UserLocation != nil {
			cfg.UserLocation = &ir.WebSearchLocation{
				Type:     t.UserLocation.Type,
				Country:  t.UserLocation.Country,
				Region:   t.UserLocation.Region,
				City:     t.UserLocation.City,
				Timezone: t.UserLocation.Timezone,
			}
		}
		return []ir.Tool{{Kind: ir.ToolKindWebSearch, WebSearch: cfg}}
	case "code_interpreter":
		return []ir.Tool{{Kind: ir.ToolKindCodeExecution, ProviderType: t.Type, Raw: t.Raw}}
	case "file_search":
		return []ir.Tool{{Kind: ir.ToolKindFileSearch, ProviderType: t.Type, Raw: t.Raw}}
	case "mcp":
		return []ir.Tool{{Kind: ir.ToolKindMCP, ProviderType: t.Type, Raw: t.Raw}}
	default:
		return []ir.Tool{{Kind: ir.ToolKindProviderRaw, ProviderType: t.Type, Raw: t.Raw}}
	}
}

func encodeTool(t ir.Tool, c *protocol.ConvertContext) []Tool {
	switch t.Kind {
	case ir.ToolKindFunction:
		return []Tool{{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.Parameters,
			Strict:      t.Strict,
		}}
	case ir.ToolKindCustom:
		return []Tool{{
			Type:        "custom",
			Name:        t.Name,
			Description: t.Description,
			Format:      t.CustomFormat,
		}}
	case ir.ToolKindWebSearch:
		wsType := "web_search"
		out := Tool{Type: wsType}
		if t.WebSearch != nil {
			if strings.HasPrefix(t.WebSearch.ToolVersion, "web_search") && !strings.HasPrefix(t.WebSearch.ToolVersion, "web_search_202") {
				out.Type = t.WebSearch.ToolVersion
			}
			out.SearchContextSize = t.WebSearch.SearchContextSize
			out.ExternalWebAccess = t.WebSearch.ExternalWebAccess
			if len(t.WebSearch.AllowedDomains) > 0 {
				out.Filters = &WebSearchFilters{AllowedDomains: append([]string(nil), t.WebSearch.AllowedDomains...)}
			}
			if t.WebSearch.UserLocation != nil {
				locType := t.WebSearch.UserLocation.Type
				if locType == "" {
					locType = "approximate"
				}
				out.UserLocation = &WebSearchLocation{
					Type:     locType,
					Country:  t.WebSearch.UserLocation.Country,
					Region:   t.WebSearch.UserLocation.Region,
					City:     t.WebSearch.UserLocation.City,
					Timezone: t.WebSearch.UserLocation.Timezone,
				}
			}
		}
		return []Tool{out}
	case ir.ToolKindCodeExecution:
		if len(t.Raw) > 0 && t.ProviderType == "code_interpreter" {
			return []Tool{{Type: "code_interpreter", Raw: t.Raw}}
		}
		return []Tool{{Type: "code_interpreter", Raw: json.RawMessage(`{"type":"code_interpreter","container":{"type":"auto"}}`)}}
	case ir.ToolKindFileSearch, ir.ToolKindMCP, ir.ToolKindProviderRaw:
		if len(t.Raw) > 0 {
			return []Tool{{Type: t.ProviderType, Raw: t.Raw}}
		}
		c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "Responses skipped hosted tool %q without raw definition", t.Kind)
		return nil
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "Responses does not support hosted tool %q", t.Kind)
		return nil
	}
}

func decodeTextFormat(tf *TextFormat) *ir.OutputFormat {
	out := &ir.OutputFormat{}
	switch tf.Type {
	case "json_object":
		out.Type = ir.OutputFormatJSONObject
		out.MIMEType = "application/json"
	case "json_schema":
		out.Type = ir.OutputFormatJSONSchema
		out.MIMEType = "application/json"
		out.Name = tf.Name
		out.Description = tf.Description
		out.Schema = tf.Schema
		out.Strict = tf.Strict
	default:
		out.Type = ir.OutputFormatText
	}
	return out
}

func encodeTextFormat(of *ir.OutputFormat) *TextFormat {
	switch of.Type {
	case ir.OutputFormatJSONObject:
		return &TextFormat{Type: "json_object"}
	case ir.OutputFormatJSONSchema:
		name := of.Name
		if name == "" {
			name = "response"
		}
		return &TextFormat{
			Type:        "json_schema",
			Name:        name,
			Description: of.Description,
			Schema:      of.Schema,
			Strict:      of.Strict,
		}
	default:
		return &TextFormat{Type: "text"}
	}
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
		case "none":
			return &ir.ToolChoice{Mode: ir.ToolChoiceNone}, nil
		case "required":
			return &ir.ToolChoice{Mode: ir.ToolChoiceRequired}, nil
		default:
			return &ir.ToolChoice{Mode: ir.ToolChoiceAuto}, nil
		}
	}
	var obj struct {
		Type  string `json:"type"`
		Name  string `json:"name"`
		Mode  string `json:"mode"`
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	if err := codec.Unmarshal(trimmed, &obj); err != nil {
		return nil, err
	}
	if obj.Type == "allowed_tools" {
		tc := &ir.ToolChoice{Mode: ir.ToolChoiceAuto}
		if obj.Mode == "required" {
			tc.Mode = ir.ToolChoiceRequired
		}
		for _, t := range obj.Tools {
			if t.Name != "" {
				tc.AllowedToolNames = append(tc.AllowedToolNames, t.Name)
			}
		}
		return tc, nil
	}
	if obj.Name != "" {
		return &ir.ToolChoice{Mode: ir.ToolChoiceTool, ToolName: obj.Name, ToolType: obj.Type}, nil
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
		toolType := tc.ToolType
		if toolType == "" {
			toolType = "function"
		}
		return codec.Marshal(map[string]string{
			"type": toolType,
			"name": tc.ToolName,
		})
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
		start, end := a.StartIndex, a.EndIndex
		out = append(out, ir.Citation{
			Type:       a.Type,
			URL:        a.URL,
			Title:      a.Title,
			StartIndex: &start,
			EndIndex:   &end,
		})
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
		a := Annotation{
			Type:  "url_citation",
			URL:   c.URL,
			Title: c.Title,
		}
		if c.StartIndex != nil {
			a.StartIndex = *c.StartIndex
		}
		if c.EndIndex != nil {
			a.EndIndex = *c.EndIndex
		}
		out = append(out, a)
	}
	return out
}

func normalizeRole(role string) ir.Role {
	switch strings.ToLower(role) {
	case "system":
		return ir.RoleSystem
	case "developer":
		return ir.RoleDeveloper
	case "assistant":
		return ir.RoleAssistant
	default:
		return ir.RoleUser
	}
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
