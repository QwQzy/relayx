package anthropic

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

const (
	defaultMaxTokens        = 4096
	defaultWebSearchVersion = "web_search_20250305"
)

// Adapter implements protocol.Adapter for Anthropic Messages API (/v1/messages).
type Adapter struct{}

func New() *Adapter { return &Adapter{} }

func (a *Adapter) Protocol() ir.Protocol { return ir.ProtocolAnthropic }

func (a *Adapter) DecodeRequestBytes(c *protocol.ConvertContext, data []byte) (*ir.Request, error) {
	var req Request
	if err := codec.Unmarshal(data, &req); err != nil {
		return nil, fmt.Errorf("anthropic: unmarshal request: %w", err)
	}
	return a.DecodeRequest(c, &req)
}

func (a *Adapter) DecodeRequest(c *protocol.ConvertContext, v any) (*ir.Request, error) {
	req, ok := v.(*Request)
	if !ok || req == nil {
		return nil, fmt.Errorf("anthropic: expected *anthropic.Request, got %T", v)
	}

	out := &ir.Request{
		SourceProtocol: ir.ProtocolAnthropic,
		Model:          req.Model,
		Temperature:    req.Temperature,
		TopP:           req.TopP,
		TopK:           req.TopK,
		StopSequences:  append([]string(nil), req.StopSequences...),
		Stream:         req.Stream,
		Extensions: ir.RequestExtensions{
			ServiceTier:  req.ServiceTier,
			Container:    req.Container,
			ContextMgmt:  req.ContextManagement,
			TopCacheCtrl: decodeCacheControl(req.CacheControl),
		},
	}

	if req.MaxTokens > 0 {
		mt := req.MaxTokens
		out.MaxTokens = &mt
	}
	if req.Metadata != nil && req.Metadata.UserID != "" {
		out.User = req.Metadata.UserID
		out.Extensions.UserID = req.Metadata.UserID
	}

	// System prompt
	if req.System.Text != nil && *req.System.Text != "" {
		out.System = append(out.System, ir.TextPart(*req.System.Text))
	} else {
		for _, b := range req.System.Blocks {
			out.System = append(out.System, decodeContentBlock(b, nil, c))
		}
	}

	// Thinking & OutputConfig
	if req.Thinking != nil || (req.OutputConfig != nil && req.OutputConfig.Effort != "") {
		rc := &ir.ReasoningConfig{}
		if req.Thinking != nil {
			switch req.Thinking.Type {
			case "enabled":
				rc.Mode = ir.ReasoningModeEnabled
				if req.Thinking.BudgetTokens > 0 {
					bt := req.Thinking.BudgetTokens
					rc.BudgetTokens = &bt
				}
			case "disabled":
				rc.Mode = ir.ReasoningModeDisabled
			case "adaptive":
				rc.Mode = ir.ReasoningModeAdaptive
			}
		}
		if req.OutputConfig != nil && req.OutputConfig.Effort != "" {
			rc.Effort = req.OutputConfig.Effort
		}
		out.Reasoning = rc
	}

	if req.OutputConfig != nil && req.OutputConfig.Format != nil {
		out.OutputFormat = &ir.OutputFormat{
			Type:     ir.OutputFormatJSONSchema,
			Schema:   req.OutputConfig.Format.Schema,
			MIMEType: "application/json",
		}
	}

	// Tools
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, decodeTool(t))
	}

	// ToolChoice
	if req.ToolChoice != nil {
		tc := &ir.ToolChoice{
			DisableParallelToolUse: req.ToolChoice.DisableParallelToolUse,
		}
		switch req.ToolChoice.Type {
		case "none":
			tc.Mode = ir.ToolChoiceNone
		case "any":
			tc.Mode = ir.ToolChoiceRequired
		case "tool":
			tc.Mode = ir.ToolChoiceTool
			tc.ToolName = req.ToolChoice.Name
			tc.ToolType = "function"
		default:
			tc.Mode = ir.ToolChoiceAuto
		}
		out.ToolChoice = tc
		if req.ToolChoice.DisableParallelToolUse != nil {
			p := !*req.ToolChoice.DisableParallelToolUse
			out.ParallelToolCalls = &p
		}
	}

	// Messages
	callNames := make(map[string]string)
	for _, m := range req.Messages {
		role := ir.RoleUser
		if m.Role == "assistant" {
			role = ir.RoleAssistant
		}
		var parts []ir.ContentPart
		if m.Content.Text != nil {
			parts = append(parts, ir.TextPart(*m.Content.Text))
		} else {
			for _, b := range m.Content.Blocks {
				if b.Type == "tool_use" && b.ID != "" {
					callNames[b.ID] = b.Name
				}
				parts = append(parts, decodeContentBlock(b, callNames, c))
			}
		}
		out.Messages = append(out.Messages, ir.Message{
			Role:    role,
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
		return nil, fmt.Errorf("anthropic: nil ir.Request")
	}

	maxTokens := resolveMaxTokens(req, c)

	out := &Request{
		Model:             req.Model,
		MaxTokens:         maxTokens,
		StopSequences:     append([]string(nil), req.StopSequences...),
		Stream:            req.Stream,
		Temperature:       req.Temperature,
		TopP:              req.TopP,
		TopK:              req.TopK,
		ServiceTier:       req.Extensions.ServiceTier,
		CacheControl:      encodeCacheControl(req.Extensions.TopCacheCtrl),
		Container:         req.Extensions.Container,
		ContextManagement: req.Extensions.ContextMgmt,
	}

	userID := req.Extensions.UserID
	if userID == "" {
		userID = req.User
	}
	if userID != "" {
		out.Metadata = &Metadata{UserID: userID}
	}

	// System prompt (preserve blocks & cache_control checkpoints)
	if len(req.System) > 0 {
		hasCache := false
		blocks := make([]ContentBlock, 0, len(req.System))
		var joined strings.Builder
		for i, p := range req.System {
			if p.Type == ir.ContentTypeText {
				if p.CacheControl != nil {
					hasCache = true
				}
				if i > 0 && joined.Len() > 0 {
					joined.WriteByte('\n')
				}
				joined.WriteString(p.Text)
				blocks = append(blocks, ContentBlock{
					Type:         "text",
					Text:         p.Text,
					CacheControl: encodeCacheControl(p.CacheControl),
				})
			}
		}
		if hasCache || len(blocks) > 1 {
			out.System = SystemPrompt{Blocks: blocks}
		} else if len(blocks) == 1 {
			s := joined.String()
			out.System = SystemPrompt{Text: &s}
		}
	}

	// Reasoning / Thinking
	if req.Reasoning != nil {
		applyReasoningConfig(out, req.Reasoning, c)
	}

	// Structured output
	if req.OutputFormat != nil && req.OutputFormat.Type == ir.OutputFormatJSONSchema && len(req.OutputFormat.Schema) > 0 {
		if out.OutputConfig == nil {
			out.OutputConfig = &OutputConfig{}
		}
		out.OutputConfig.Format = &OutputFormat{
			Type:   "json_schema",
			Schema: req.OutputFormat.Schema,
		}
	} else if req.OutputFormat != nil && req.OutputFormat.Type == ir.OutputFormatJSONObject {
		c.AddDiagnostic(ir.SeverityWarning, "json_object_not_native", "output_config", "Anthropic Messages API requires json_schema rather than bare json_object")
	}

	// Tools
	for _, t := range req.Tools {
		encoded, ok := encodeTool(t, c)
		if ok {
			out.Tools = append(out.Tools, encoded)
		}
	}

	// ToolChoice
	if req.ToolChoice != nil {
		tc := &ToolChoice{}
		switch req.ToolChoice.Mode {
		case ir.ToolChoiceNone:
			tc.Type = "none"
		case ir.ToolChoiceRequired:
			tc.Type = "any"
		case ir.ToolChoiceTool:
			tc.Type = "tool"
			tc.Name = req.ToolChoice.ToolName
		default:
			tc.Type = "auto"
		}
		if req.ToolChoice.DisableParallelToolUse != nil {
			tc.DisableParallelToolUse = req.ToolChoice.DisableParallelToolUse
		} else if req.ParallelToolCalls != nil && !*req.ParallelToolCalls {
			disable := true
			tc.DisableParallelToolUse = &disable
		}
		out.ToolChoice = tc
	}

	// Messages: Anthropic requires alternating user/assistant turns, with tool_result inside user messages.
	for _, m := range req.Messages {
		role := "user"
		if m.Role == ir.RoleAssistant {
			role = "assistant"
		} else if m.Role == ir.RoleSystem || m.Role == ir.RoleDeveloper {
			// Mid-conversation system/developer messages cannot be placed in top-level system; fold into user turn.
			c.AddDiagnostic(ir.SeverityInfo, "mid_system_mapped_to_user", "messages", "mid-conversation %s message converted to user turn for Anthropic", m.Role)
		}

		blocks, err := encodeContentParts(m.Content, c)
		if err != nil {
			return nil, err
		}
		if len(blocks) == 0 {
			continue
		}

		// Merge consecutive turns of the same role to satisfy Anthropic alternation contract.
		if n := len(out.Messages); n > 0 && out.Messages[n-1].Role == role {
			prev := &out.Messages[n-1]
			if prev.Content.Text != nil {
				prev.Content.Blocks = []ContentBlock{{Type: "text", Text: *prev.Content.Text}}
				prev.Content.Text = nil
			}
			prev.Content.Blocks = append(prev.Content.Blocks, blocks...)
			continue
		}

		if len(blocks) == 1 && blocks[0].Type == "text" && blocks[0].CacheControl == nil && len(blocks[0].Citations) == 0 {
			out.Messages = append(out.Messages, Message{
				Role:    role,
				Content: StringContent(blocks[0].Text),
			})
		} else {
			out.Messages = append(out.Messages, Message{
				Role:    role,
				Content: BlocksContent(blocks),
			})
		}
	}

	// Report unsupported sampling controls explicitly.
	if req.PresencePenalty != nil || req.FrequencyPenalty != nil {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_penalties", "penalties", "Anthropic Messages API does not support presence/frequency penalties; omitted")
	}
	if req.Seed != nil {
		c.AddDiagnostic(ir.SeverityWarning, "unsupported_seed", "seed", "Anthropic Messages API does not support seed; omitted")
	}

	return out, nil
}

func resolveMaxTokens(req *ir.Request, c *protocol.ConvertContext) int {
	if req.MaxTokens != nil && *req.MaxTokens > 0 {
		return *req.MaxTokens
	}
	if c.Options != nil && c.Options.AnthropicDefaultMaxTokens != nil {
		if v := c.Options.AnthropicDefaultMaxTokens(req.Model); v > 0 {
			c.AddDiagnostic(ir.SeverityInfo, "anthropic_default_max_tokens", "max_tokens", "filled required Anthropic max_tokens=%d from host callback", v)
			return v
		}
	}
	c.AddDiagnostic(ir.SeverityInfo, "anthropic_default_max_tokens", "max_tokens", "filled required Anthropic max_tokens=%d default", defaultMaxTokens)
	return defaultMaxTokens
}

func applyReasoningConfig(out *Request, rc *ir.ReasoningConfig, c *protocol.ConvertContext) {
	switch rc.Mode {
	case ir.ReasoningModeDisabled:
		out.Thinking = &ThinkingConfig{Type: "disabled"}
	case ir.ReasoningModeAdaptive:
		out.Thinking = &ThinkingConfig{Type: "adaptive"}
	case ir.ReasoningModeEnabled:
		budget := 0
		if rc.BudgetTokens != nil && *rc.BudgetTokens > 0 {
			budget = *rc.BudgetTokens
		} else if rc.Effort != "" {
			budget = effortToBudget(rc.Effort)
		} else {
			budget = 4096
		}
		if budget < 1024 {
			budget = 1024
			c.AddDiagnostic(ir.SeverityInfo, "anthropic_budget_adjusted", "thinking.budget_tokens", "raised Anthropic thinking budget_tokens to minimum 1024")
		}
		if out.MaxTokens <= budget {
			out.MaxTokens = budget + 1024
			c.AddDiagnostic(ir.SeverityInfo, "anthropic_max_tokens_raised", "max_tokens", "raised Anthropic max_tokens to %d so it exceeds budget_tokens %d", out.MaxTokens, budget)
		}
		out.Thinking = &ThinkingConfig{
			Type:         "enabled",
			BudgetTokens: budget,
		}
	}

	if rc.Effort != "" {
		effort := normalizeAnthropicEffort(rc.Effort)
		if effort != "" {
			if out.OutputConfig == nil {
				out.OutputConfig = &OutputConfig{}
			}
			out.OutputConfig.Effort = effort
		}
	}
}

func effortToBudget(effort string) int {
	switch strings.ToLower(effort) {
	case "minimal", "low":
		return 2048
	case "medium":
		return 8192
	case "high":
		return 16384
	case "max", "xhigh":
		return 32768
	default:
		return 4096
	}
}

func normalizeAnthropicEffort(effort string) string {
	switch strings.ToLower(effort) {
	case "minimal", "low":
		return "low"
	case "medium":
		return "medium"
	case "high":
		return "high"
	case "max", "xhigh":
		return "max"
	default:
		return ""
	}
}

func decodeContentBlock(b ContentBlock, callNames map[string]string, c *protocol.ConvertContext) ir.ContentPart {
	cc := decodeCacheControl(b.CacheControl)
	switch b.Type {
	case "text":
		return ir.ContentPart{
			Type:         ir.ContentTypeText,
			Text:         b.Text,
			Citations:    decodeCitations(b.Citations),
			CacheControl: cc,
		}
	case "thinking":
		return ir.ContentPart{
			Type: ir.ContentTypeThinking,
			Thinking: &ir.ThinkingBlock{
				Text:      b.Thinking,
				Signature: b.Signature,
			},
			CacheControl: cc,
		}
	case "redacted_thinking":
		return ir.ContentPart{
			Type: ir.ContentTypeRedactedThinking,
			Thinking: &ir.ThinkingBlock{
				EncryptedContent: b.Data,
			},
			CacheControl: cc,
		}
	case "image":
		return ir.ContentPart{
			Type:         ir.ContentTypeImage,
			Media:        decodeMediaSource(b.Source, b.Title, b.Context, "image/png"),
			CacheControl: cc,
		}
	case "document":
		if b.Source != nil && b.Source.Type == "content" && b.Source.Content != nil {
			var sb strings.Builder
			if b.Title != "" {
				sb.WriteString("[Document: ")
				sb.WriteString(b.Title)
				sb.WriteString("]\n")
			}
			if b.Source.Content.Text != nil {
				sb.WriteString(*b.Source.Content.Text)
			} else {
				for _, nb := range b.Source.Content.Blocks {
					if nb.Type == "text" {
						sb.WriteString(nb.Text)
					}
				}
			}
			return ir.ContentPart{
				Type: ir.ContentTypeFile,
				Media: &ir.MediaSource{
					Type:            ir.MediaSourcePlainText,
					MediaType:       "text/plain",
					Data:            sb.String(),
					Filename:        b.Title,
					DocumentContext: b.Context,
				},
				CacheControl: cc,
			}
		}
		return ir.ContentPart{
			Type:         ir.ContentTypeFile,
			Media:        decodeMediaSource(b.Source, b.Title, b.Context, "application/pdf"),
			CacheControl: cc,
		}
	case "search_result":
		var sb strings.Builder
		if b.Title != "" {
			sb.WriteString(b.Title)
			if b.SourceURL != "" {
				sb.WriteString(" (")
				sb.WriteString(b.SourceURL)
				sb.WriteByte(')')
			}
			sb.WriteByte('\n')
		}
		if b.Content != nil {
			if b.Content.Text != nil {
				sb.WriteString(*b.Content.Text)
			} else {
				for _, nb := range b.Content.Blocks {
					if nb.Type == "text" {
						sb.WriteString(nb.Text)
					}
				}
			}
		}
		var cits []ir.Citation
		if b.SourceURL != "" {
			cits = []ir.Citation{{Type: "url_citation", URL: b.SourceURL, Title: b.Title}}
		}
		return ir.ContentPart{
			Type:         ir.ContentTypeText,
			Text:         sb.String(),
			Citations:    cits,
			CacheControl: cc,
		}
	case "tool_use":
		args := "{}"
		if len(b.Input) > 0 {
			args = string(bytes.TrimSpace(b.Input))
		}
		return ir.ContentPart{
			Type: ir.ContentTypeToolCall,
			ToolCall: &ir.ToolCall{
				ID:        b.ID,
				CallID:    b.ID,
				Name:      b.Name,
				Arguments: args,
			},
			CacheControl: cc,
		}
	case "tool_result":
		var nested []ir.ContentPart
		if b.Content != nil {
			if b.Content.Text != nil {
				nested = append(nested, ir.TextPart(*b.Content.Text))
			} else {
				for _, nb := range b.Content.Blocks {
					nested = append(nested, decodeContentBlock(nb, callNames, c))
				}
			}
		}
		name := ""
		if callNames != nil {
			name = callNames[b.ToolUseID]
		}
		isErr := b.IsError != nil && *b.IsError
		return ir.ContentPart{
			Type: ir.ContentTypeToolResult,
			ToolResult: &ir.ToolResult{
				ToolCallID: b.ToolUseID,
				Name:       name,
				Content:    nested,
				IsError:    isErr,
			},
			CacheControl: cc,
		}
	case "server_tool_use":
		return ir.ContentPart{
			Type: ir.ContentTypeServerToolUse,
			ServerToolUse: &ir.ServerToolUse{
				ID:    b.ID,
				Name:  b.Name,
				Type:  b.Type,
				Input: b.Input,
			},
			CacheControl: cc,
		}
	default:
		if strings.HasSuffix(b.Type, "_tool_result") {
			raw, _ := codec.Marshal(b)
			return ir.ContentPart{
				Type: ir.ContentTypeServerToolResult,
				ServerToolResult: &ir.ServerToolResult{
					ToolUseID: b.ToolUseID,
					Type:      b.Type,
					IsError:   b.IsError != nil && *b.IsError,
					Raw:       raw,
				},
				CacheControl: cc,
			}
		}
		c.AddDiagnostic(ir.SeverityWarning, "unknown_content_block", "messages.content", "skipped unknown Anthropic block type %q", b.Type)
		return ir.ContentPart{Type: ir.ContentTypeText, Text: b.Text}
	}
}

func encodeContentParts(parts []ir.ContentPart, c *protocol.ConvertContext) ([]ContentBlock, error) {
	blocks := make([]ContentBlock, 0, len(parts))
	for _, p := range parts {
		cc := encodeCacheControl(p.CacheControl)
		switch p.Type {
		case ir.ContentTypeText:
			blocks = append(blocks, ContentBlock{
				Type:         "text",
				Text:         p.Text,
				Citations:    encodeCitations(p.Citations),
				CacheControl: cc,
			})
		case ir.ContentTypeRefusal:
			blocks = append(blocks, ContentBlock{
				Type:         "text",
				Text:         p.Text,
				CacheControl: cc,
			})
		case ir.ContentTypeThinking:
			if p.Thinking != nil {
				text := p.Thinking.Text
				if text == "" && len(p.Thinking.Summary) > 0 {
					text = strings.Join(p.Thinking.Summary, "\n")
				}
				if p.Thinking.Signature != "" {
					blocks = append(blocks, ContentBlock{
						Type:         "thinking",
						Thinking:     text,
						Signature:    p.Thinking.Signature,
						CacheControl: cc,
					})
				} else if text != "" {
					// Anthropic requires a valid signature on assistant thinking blocks sent back in history.
					// Without a signature, emit a warning and omit to avoid upstream 400 validation errors.
					c.AddDiagnostic(ir.SeverityWarning, "thinking_without_signature_omitted", "messages", "Anthropic requires signature on thinking history blocks; unsigned thinking omitted")
				}
			}
		case ir.ContentTypeRedactedThinking:
			if p.Thinking != nil && p.Thinking.EncryptedContent != "" {
				blocks = append(blocks, ContentBlock{
					Type:         "redacted_thinking",
					Data:         p.Thinking.EncryptedContent,
					CacheControl: cc,
				})
			}
		case ir.ContentTypeImage:
			if p.Media != nil {
				src, err := encodeImageMediaSource(p.Media, c)
				if err != nil {
					return nil, err
				}
				blocks = append(blocks, ContentBlock{
					Type:         "image",
					Source:       src,
					CacheControl: cc,
				})
			}
		case ir.ContentTypeFile:
			if p.Media != nil {
				src, err := encodeDocumentMediaSource(p.Media, c)
				if err != nil {
					return nil, err
				}
				blocks = append(blocks, ContentBlock{
					Type:         "document",
					Source:       src,
					Title:        p.Media.Filename,
					Context:      p.Media.DocumentContext,
					CacheControl: cc,
				})
			}
		case ir.ContentTypeAudio:
			c.AddDiagnostic(ir.SeverityError, "unsupported_media_type", "messages.content", "Anthropic Messages API does not support audio content blocks; omitted")
		case ir.ContentTypeVideo:
			c.AddDiagnostic(ir.SeverityError, "unsupported_media_type", "messages.content", "Anthropic Messages API does not support video content blocks; omitted")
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
				input := normalizeJSONObject(p.ToolCall.Arguments)
				blocks = append(blocks, ContentBlock{
					Type:         "tool_use",
					ID:           id,
					Name:         name,
					Input:        input,
					CacheControl: cc,
				})
			}
		case ir.ContentTypeToolResult:
			if p.ToolResult != nil {
				nested, err := encodeContentParts(p.ToolResult.Content, c)
				if err != nil {
					return nil, err
				}
				var content MessageContent
				if len(nested) == 1 && nested[0].Type == "text" && nested[0].CacheControl == nil {
					content = StringContent(nested[0].Text)
				} else if len(nested) > 0 {
					content = BlocksContent(nested)
				} else {
					content = StringContent("")
				}
				var isErr *bool
				if p.ToolResult.IsError {
					v := true
					isErr = &v
				}
				blocks = append(blocks, ContentBlock{
					Type:         "tool_result",
					ToolUseID:    p.ToolResult.ToolCallID,
					Content:      &content,
					IsError:      isErr,
					CacheControl: cc,
				})
			}
		case ir.ContentTypeServerToolUse:
			if p.ServerToolUse != nil {
				blocks = append(blocks, ContentBlock{
					Type:         "server_tool_use",
					ID:           p.ServerToolUse.ID,
					Name:         p.ServerToolUse.Name,
					Input:        p.ServerToolUse.Input,
					CacheControl: cc,
				})
			}
		default:
			c.AddDiagnostic(ir.SeverityWarning, "unsupported_content_part", "messages", "Anthropic skipped unsupported part type %q", p.Type)
		}
	}
	return blocks, nil
}

func decodeMediaSource(s *MediaSource, filename, docCtx, fallbackMIME string) *ir.MediaSource {
	if s == nil {
		return nil
	}
	switch s.Type {
	case "base64":
		mt := s.MediaType
		if mt == "" {
			mt = ir.InferMIMEType(filename, fallbackMIME)
		}
		return &ir.MediaSource{
			Type:            ir.MediaSourceBase64,
			MediaType:       mt,
			Data:            s.Data,
			Filename:        filename,
			DocumentContext: docCtx,
		}
	case "text":
		mt := s.MediaType
		if mt == "" {
			mt = "text/plain"
		}
		return &ir.MediaSource{
			Type:            ir.MediaSourcePlainText,
			MediaType:       mt,
			Data:            s.Data,
			Filename:        filename,
			DocumentContext: docCtx,
		}
	case "url":
		return &ir.MediaSource{
			Type:            ir.MediaSourceURL,
			URL:             s.URL,
			MediaType:       ir.InferMIMEType(filename, ir.InferMIMEType(s.URL, fallbackMIME)),
			Filename:        filename,
			DocumentContext: docCtx,
		}
	case "file":
		return &ir.MediaSource{
			Type:            ir.MediaSourceFileID,
			FileID:          s.FileID,
			MediaType:       ir.InferMIMEType(filename, fallbackMIME),
			Filename:        filename,
			DocumentContext: docCtx,
		}
	default:
		return &ir.MediaSource{
			Type:            ir.MediaSourceBase64,
			MediaType:       s.MediaType,
			Data:            s.Data,
			Filename:        filename,
			DocumentContext: docCtx,
		}
	}
}

func encodeImageMediaSource(m *ir.MediaSource, c *protocol.ConvertContext) (*MediaSource, error) {
	switch m.Type {
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = "image/png"
		}
		return &MediaSource{Type: "base64", MediaType: mt, Data: m.Data}, nil
	case ir.MediaSourceFileID:
		return &MediaSource{Type: "file", FileID: m.FileID}, nil
	case ir.MediaSourceURL:
		return &MediaSource{Type: "url", URL: m.URL}, nil
	case ir.MediaSourceFileURI:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.FileURI)
			if err != nil {
				return nil, fmt.Errorf("anthropic: resolve media uri %q: %w", m.FileURI, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = "image/png"
			}
			return &MediaSource{Type: "base64", MediaType: mt, Data: resolved.Data}, nil
		}
		return &MediaSource{Type: "url", URL: m.FileURI}, nil
	default:
		return &MediaSource{Type: "url", URL: m.URL}, nil
	}
}

func encodeDocumentMediaSource(m *ir.MediaSource, c *protocol.ConvertContext) (*MediaSource, error) {
	switch m.Type {
	case ir.MediaSourcePlainText:
		mt := m.MediaType
		if mt == "" {
			mt = "text/plain"
		}
		return &MediaSource{Type: "text", MediaType: mt, Data: m.Data}, nil
	case ir.MediaSourceBase64:
		mt := m.MediaType
		if mt == "" {
			mt = ir.InferMIMEType(m.Filename, "application/pdf")
		}
		// Anthropic document blocks accept base64 for application/pdf and plain text for text/*.
		if strings.HasPrefix(strings.ToLower(mt), "text/") {
			if decoded, ok := ir.Base64ToPlainText(m.Data); ok {
				return &MediaSource{Type: "text", MediaType: "text/plain", Data: decoded}, nil
			}
		}
		return &MediaSource{Type: "base64", MediaType: mt, Data: m.Data}, nil
	case ir.MediaSourceFileID:
		return &MediaSource{Type: "file", FileID: m.FileID}, nil
	case ir.MediaSourceURL:
		return &MediaSource{Type: "url", URL: m.URL}, nil
	case ir.MediaSourceFileURI:
		if c.Options != nil && c.Options.MediaResolver != nil {
			resolved, err := c.Options.MediaResolver.ResolveURL(c.Ctx, m.FileURI)
			if err != nil {
				return nil, fmt.Errorf("anthropic: resolve document uri %q: %w", m.FileURI, err)
			}
			mt := resolved.MediaType
			if mt == "" {
				mt = "application/pdf"
			}
			return &MediaSource{Type: "base64", MediaType: mt, Data: resolved.Data}, nil
		}
		return &MediaSource{Type: "url", URL: m.FileURI}, nil
	default:
		return &MediaSource{Type: "url", URL: m.URL}, nil
	}
}

func decodeTool(t Tool) ir.Tool {
	if isWebSearchType(t.Type) {
		cfg := &ir.WebSearchConfig{
			ToolVersion:    t.Type,
			MaxUses:        t.MaxUses,
			AllowedDomains: append([]string(nil), t.AllowedDomains...),
			BlockedDomains: append([]string(nil), t.BlockedDomains...),
		}
		if t.UserLocation != nil {
			cfg.UserLocation = &ir.WebSearchLocation{
				Type:     t.UserLocation.Type,
				City:     t.UserLocation.City,
				Region:   t.UserLocation.Region,
				Country:  t.UserLocation.Country,
				Timezone: t.UserLocation.Timezone,
			}
		}
		return ir.Tool{
			Kind:         ir.ToolKindWebSearch,
			Name:         t.Name,
			WebSearch:    cfg,
			CacheControl: decodeCacheControl(t.CacheControl),
		}
	}
	if t.Type != "" && t.Type != "custom" {
		return ir.Tool{
			Kind:         ir.ToolKindProviderRaw,
			Name:         t.Name,
			ProviderType: t.Type,
			Raw:          t.Raw,
			CacheControl: decodeCacheControl(t.CacheControl),
		}
	}
	return ir.Tool{
		Kind:         ir.ToolKindFunction,
		Name:         t.Name,
		Description:  t.Description,
		Parameters:   t.InputSchema,
		Strict:       t.Strict,
		CacheControl: decodeCacheControl(t.CacheControl),
		DeferLoading: t.DeferLoading,
	}
}

func encodeTool(t ir.Tool, c *protocol.ConvertContext) (Tool, bool) {
	switch t.Kind {
	case ir.ToolKindFunction, ir.ToolKindCustom:
		schema := t.Parameters
		if len(bytes.TrimSpace(schema)) == 0 {
			schema = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		var ts *ir.ToolSessionState
		if c.Options != nil {
			ts = c.Options.ToolState
		}
		name := ts.FlattenToolName(t.Namespace, t.Name)
		if t.Kind == ir.ToolKindCustom {
			c.AddDiagnostic(ir.SeverityInfo, "custom_tool_adapted", "tools", "adapted custom tool %q to Anthropic function tool", name)
		}
		return Tool{
			Name:         name,
			Description:  t.Description,
			InputSchema:  schema,
			Strict:       t.Strict,
			CacheControl: encodeCacheControl(t.CacheControl),
			DeferLoading: t.DeferLoading,
		}, true
	case ir.ToolKindWebSearch:
		ver := defaultWebSearchVersion
		if c.Options != nil && c.Options.AnthropicWebSearchVersion != "" {
			ver = c.Options.AnthropicWebSearchVersion
		} else if t.WebSearch != nil && strings.HasPrefix(t.WebSearch.ToolVersion, "web_search_202") {
			ver = t.WebSearch.ToolVersion
		}
		out := Tool{
			Type:         ver,
			Name:         "web_search",
			CacheControl: encodeCacheControl(t.CacheControl),
		}
		if t.WebSearch != nil {
			out.MaxUses = t.WebSearch.MaxUses
			out.AllowedDomains = append([]string(nil), t.WebSearch.AllowedDomains...)
			out.BlockedDomains = append([]string(nil), t.WebSearch.BlockedDomains...)
			if t.WebSearch.UserLocation != nil {
				locType := t.WebSearch.UserLocation.Type
				if locType == "" {
					locType = "approximate"
				}
				out.UserLocation = &WebSearchLocation{
					Type:     locType,
					City:     t.WebSearch.UserLocation.City,
					Region:   t.WebSearch.UserLocation.Region,
					Country:  t.WebSearch.UserLocation.Country,
					Timezone: t.WebSearch.UserLocation.Timezone,
				}
			}
		}
		return out, true
	case ir.ToolKindProviderRaw:
		if len(t.Raw) > 0 {
			return Tool{Type: t.ProviderType, Raw: t.Raw}, true
		}
		c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "Anthropic skipped unsupported hosted tool %q", t.ProviderType)
		return Tool{}, false
	default:
		c.AddDiagnostic(ir.SeverityError, "unsupported_hosted_tool", "tools", "Anthropic does not support hosted tool %q; omitted", t.Kind)
		return Tool{}, false
	}
}

func decodeCacheControl(cc *CacheControl) *ir.CacheControl {
	if cc == nil {
		return nil
	}
	return &ir.CacheControl{Type: cc.Type, TTL: cc.TTL}
}

func encodeCacheControl(cc *ir.CacheControl) *CacheControl {
	if cc == nil {
		return nil
	}
	return &CacheControl{Type: cc.Type, TTL: cc.TTL}
}

func decodeCitations(cits []Citation) []ir.Citation {
	if len(cits) == 0 {
		return nil
	}
	out := make([]ir.Citation, 0, len(cits))
	for _, c := range cits {
		out = append(out, ir.Citation{
			Type:          c.Type,
			URL:           c.URL,
			Title:         c.Title,
			CitedText:     c.CitedText,
			StartIndex:    c.StartIndex,
			EndIndex:      c.EndIndex,
			DocumentIndex: c.DocumentIndex,
		})
	}
	return out
}

func encodeCitations(cits []ir.Citation) []Citation {
	if len(cits) == 0 {
		return nil
	}
	out := make([]Citation, 0, len(cits))
	for _, c := range cits {
		out = append(out, Citation{
			Type:          c.Type,
			URL:           c.URL,
			Title:         c.Title,
			CitedText:     c.CitedText,
			StartIndex:    c.StartIndex,
			EndIndex:      c.EndIndex,
			DocumentIndex: c.DocumentIndex,
		})
	}
	return out
}

func normalizeJSONObject(raw string) json.RawMessage {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return json.RawMessage(`{}`)
	}
	if json.Valid([]byte(trimmed)) && trimmed[0] == '{' {
		return json.RawMessage(trimmed)
	}
	// Wrap non-object / custom-tool string inputs safely as {"input": ...}
	b, err := codec.Marshal(map[string]string{"input": raw})
	if err != nil {
		return json.RawMessage(`{}`)
	}
	return b
}
