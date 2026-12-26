package responses

import (
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
	"github.com/qwqzy/relayx/protocol/openai"
)

func (a *Adapter) DecodeResponseBytes(c *protocol.ConvertContext, data []byte) (*ir.Response, error) {
	var resp Response
	if err := codec.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("openai/responses: unmarshal response: %w", err)
	}
	return a.DecodeResponse(c, &resp)
}

func (a *Adapter) DecodeResponse(c *protocol.ConvertContext, v any) (*ir.Response, error) {
	resp, ok := v.(*Response)
	if !ok || resp == nil {
		return nil, fmt.Errorf("openai/responses: expected *responses.Response, got %T", v)
	}

	out := &ir.Response{
		SourceProtocol: ir.ProtocolOpenAIResponses,
		ID:             resp.ID,
		Model:          resp.Model,
		CreatedAt:      resp.CreatedAt,
		Status:         resp.Status,
		ServiceTier:    resp.ServiceTier,
		Usage:          decodeUsage(resp.Usage),
		RawError:       resp.Error,
	}
	if resp.IncompleteDetails != nil {
		out.IncompleteReason = resp.IncompleteDetails.Reason
	}

	var parts []ir.ContentPart
	hasToolCall := false
	hasRefusal := false

	for _, item := range resp.Output {
		switch item.Type {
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
			parts = append(parts, ir.ContentPart{
				Type:     ir.ContentTypeThinking,
				Thinking: tb,
			})
		case "message":
			for _, ci := range item.Content {
				switch ci.Type {
				case "output_text", "text":
					parts = append(parts, ir.ContentPart{
						Type:      ir.ContentTypeText,
						Text:      ci.Text,
						Citations: decodeAnnotations(ci.Annotations),
					})
				case "refusal":
					hasRefusal = true
					parts = append(parts, ir.ContentPart{
						Type: ir.ContentTypeRefusal,
						Text: ci.Refusal,
					})
				}
			}
		case "function_call":
			hasToolCall = true
			parts = append(parts, ir.ContentPart{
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
			hasToolCall = true
			parts = append(parts, ir.ContentPart{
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
		case "image_generation_call":
			if item.Result != "" {
				mt := "image/png"
				if item.OutputFormat != "" {
					mt = "image/" + item.OutputFormat
				}
				parts = append(parts, ir.ContentPart{
					Type: ir.ContentTypeImage,
					Media: &ir.MediaSource{
						Type:      ir.MediaSourceBase64,
						MediaType: mt,
						Data:      item.Result,
					},
				})
			}
		default:
			if item.Type != "" {
				raw, _ := codec.Marshal(item)
				parts = append(parts, ir.ContentPart{
					Type: ir.ContentTypeServerToolUse,
					ServerToolUse: &ir.ServerToolUse{
						ID:     item.ID,
						Type:   item.Type,
						Status: item.Status,
						Input:  item.Action,
						Raw:    raw,
					},
				})
			}
		}
	}

	stop := mapStatusToStopReason(resp.Status, out.IncompleteReason, hasToolCall, hasRefusal)
	out.Candidates = []ir.Candidate{{
		Index:      0,
		Role:       ir.RoleAssistant,
		Content:    parts,
		StopReason: stop,
	}}
	return out, nil
}

func (a *Adapter) EncodeResponseBytes(c *protocol.ConvertContext, resp *ir.Response) ([]byte, error) {
	dtoResp, err := a.EncodeResponse(c, resp)
	if err != nil {
		return nil, err
	}
	return codec.Marshal(dtoResp)
}

func (a *Adapter) EncodeResponse(c *protocol.ConvertContext, resp *ir.Response) (any, error) {
	if resp == nil {
		return nil, fmt.Errorf("openai/responses: nil ir.Response")
	}

	out := &Response{
		ID:          resp.ID,
		Object:      "response",
		CreatedAt:   resp.CreatedAt,
		Status:      "completed",
		Model:       resp.Model,
		Output:      []OutputItem{},
		Usage:       encodeUsage(resp.Usage),
		Error:       resp.RawError,
		ServiceTier: resp.ServiceTier,
	}

	cand := resp.PrimaryCandidate()
	if cand == nil {
		return out, nil
	}

	if cand.StopReason == ir.StopReasonMaxTokens || cand.StopReason == ir.StopReasonIncomplete {
		out.Status = "incomplete"
		reason := resp.IncompleteReason
		if reason == "" {
			reason = "max_output_tokens"
		}
		out.IncompleteDetails = &IncompleteDetails{Reason: reason}
	} else if cand.StopReason == ir.StopReasonContentFilter {
		out.Status = "incomplete"
		out.IncompleteDetails = &IncompleteDetails{Reason: "content_filter"}
	}

	var msgContent []ContentItem
	itemSeq := 0
	nextID := func(prefix string) string {
		itemSeq++
		return fmt.Sprintf("%s_%d", prefix, itemSeq)
	}
	flushMsg := func() {
		if len(msgContent) == 0 {
			return
		}
		out.Output = append(out.Output, OutputItem{
			Type:    "message",
			ID:      nextID("msg"),
			Status:  "completed",
			Role:    "assistant",
			Content: msgContent,
		})
		msgContent = nil
	}

	for _, p := range cand.Content {
		switch p.Type {
		case ir.ContentTypeThinking:
			if p.Thinking != nil {
				flushMsg()
				id := p.Thinking.ID
				if id == "" {
					id = nextID("rs")
				}
				ri := OutputItem{
					Type:             "reasoning",
					ID:               id,
					Status:           "completed",
					EncryptedContent: p.Thinking.EncryptedContent,
				}
				for _, s := range p.Thinking.Summary {
					ri.Summary = append(ri.Summary, SummaryText{Type: "summary_text", Text: s})
				}
				if len(ri.Summary) == 0 && p.Thinking.Text != "" {
					ri.Summary = append(ri.Summary, SummaryText{Type: "summary_text", Text: p.Thinking.Text})
				}
				out.Output = append(out.Output, ri)
			}
		case ir.ContentTypeText:
			msgContent = append(msgContent, ContentItem{
				Type:        "output_text",
				Text:        p.Text,
				Annotations: encodeAnnotations(p.Citations),
			})
		case ir.ContentTypeRefusal:
			msgContent = append(msgContent, ContentItem{
				Type:    "refusal",
				Refusal: p.Text,
			})
		case ir.ContentTypeImage:
			if p.Media != nil && p.Media.Data != "" {
				flushMsg()
				format := "png"
				if p.Media.MediaType != "" {
					if _, after, ok := strings.Cut(p.Media.MediaType, "/"); ok && after != "" {
						format = after
					}
				}
				out.Output = append(out.Output, OutputItem{
					Type:         "image_generation_call",
					ID:           nextID("ig"),
					Status:       "completed",
					Result:       p.Media.Data,
					OutputFormat: format,
				})
			}
		case ir.ContentTypeToolCall:
			if p.ToolCall != nil {
				flushMsg()
				callID := p.ToolCall.CallID
				if callID == "" {
					callID = p.ToolCall.ID
				}
				itemID := p.ToolCall.ID
				if itemID == "" {
					itemID = nextID("fc")
				}
				var ts *ir.ToolSessionState
				if c.Options != nil {
					ts = c.Options.ToolState
				}
				ns, toolName := ts.ResolveToolName(p.ToolCall.Namespace, p.ToolCall.Name)
				isCustom := p.ToolCall.IsCustom || ts.IsCustomTool(p.ToolCall.Name) || ts.IsCustomTool(toolName)
				if isCustom {
					out.Output = append(out.Output, OutputItem{
						Type:      "custom_tool_call",
						ID:        itemID,
						Status:    "completed",
						CallID:    callID,
						Name:      toolName,
						Namespace: ns,
						Input:     p.ToolCall.Arguments,
					})
				} else {
					args := p.ToolCall.Arguments
					if args == "" {
						args = "{}"
					}
					out.Output = append(out.Output, OutputItem{
						Type:      "function_call",
						ID:        itemID,
						Status:    "completed",
						CallID:    callID,
						Name:      toolName,
						Namespace: ns,
						Arguments: args,
					})
				}
			}
		case ir.ContentTypeServerToolUse:
			if p.ServerToolUse != nil {
				flushMsg()
				id := p.ServerToolUse.ID
				if id == "" {
					id = nextID("ws")
				}
				itemType := p.ServerToolUse.Type
				if itemType == "" || itemType == "server_tool_use" {
					if p.ServerToolUse.Name == "" || strings.Contains(p.ServerToolUse.Name, "web_search") {
						itemType = "web_search_call"
					} else {
						itemType = p.ServerToolUse.Name
					}
				}
				status := p.ServerToolUse.Status
				if status == "" {
					status = "completed"
				}
				out.Output = append(out.Output, OutputItem{
					Type:   itemType,
					ID:     id,
					Status: status,
					Action: p.ServerToolUse.Input,
				})
			}
		}
	}

	flushMsg()
	return out, nil
}

func decodeUsage(u *Usage) *ir.Usage {
	if u == nil {
		return nil
	}
	out := &ir.Usage{
		InputTokens:    u.InputTokens,
		OutputTokens:   u.OutputTokens,
		TotalTokens:    u.TotalTokens,
		SourceProtocol: ir.ProtocolOpenAIResponses,
	}
	if u.InputTokensDetails != nil {
		out.CacheReadTokens = u.InputTokensDetails.CachedTokens
	}
	if u.OutputTokensDetails != nil {
		out.ReasoningTokens = u.OutputTokensDetails.ReasoningTokens
	}
	if out.TotalTokens == 0 {
		out.TotalTokens = out.InputTokens + out.OutputTokens
	}
	if raw, err := codec.Marshal(u); err == nil {
		out.RawProvider = raw
	}
	return out
}

func encodeUsage(u *ir.Usage) *Usage {
	if u == nil {
		return nil
	}
	total := u.TotalTokens
	if total == 0 {
		total = u.InputTokens + u.OutputTokens
	}
	out := &Usage{
		InputTokens:  u.InputTokens,
		OutputTokens: u.OutputTokens,
		TotalTokens:  total,
	}
	if u.CacheReadTokens > 0 {
		out.InputTokensDetails = &openai.InputTokensDetails{CachedTokens: u.CacheReadTokens}
	}
	if u.ReasoningTokens > 0 {
		out.OutputTokensDetails = &openai.OutputTokensDetails{ReasoningTokens: u.ReasoningTokens}
	}
	return out
}

func mapStatusToStopReason(status, incompleteReason string, hasToolCall, hasRefusal bool) ir.StopReason {
	switch status {
	case "incomplete":
		if incompleteReason == "content_filter" {
			return ir.StopReasonContentFilter
		}
		return ir.StopReasonMaxTokens
	case "failed":
		return ir.StopReasonIncomplete
	default:
		if hasToolCall {
			return ir.StopReasonToolUse
		}
		if hasRefusal {
			return ir.StopReasonContentFilter
		}
		return ir.StopReasonEndTurn
	}
}
