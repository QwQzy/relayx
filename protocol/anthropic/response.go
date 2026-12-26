package anthropic

import (
	"fmt"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

func (a *Adapter) DecodeResponseBytes(c *protocol.ConvertContext, data []byte) (*ir.Response, error) {
	var resp Response
	if err := codec.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("anthropic: unmarshal response: %w", err)
	}
	return a.DecodeResponse(c, &resp)
}

func (a *Adapter) DecodeResponse(c *protocol.ConvertContext, v any) (*ir.Response, error) {
	resp, ok := v.(*Response)
	if !ok || resp == nil {
		return nil, fmt.Errorf("anthropic: expected *anthropic.Response, got %T", v)
	}

	parts := make([]ir.ContentPart, 0, len(resp.Content))
	for _, b := range resp.Content {
		parts = append(parts, decodeContentBlock(b, nil, c))
	}

	stopReason := ir.StopReasonEndTurn
	if resp.StopReason != nil {
		stopReason = mapStopReasonToIR(*resp.StopReason)
	}
	stopSeq := ""
	if resp.StopSequence != nil {
		stopSeq = *resp.StopSequence
	}

	status := "completed"
	incompleteReason := ""
	if stopReason == ir.StopReasonMaxTokens {
		status = "incomplete"
		incompleteReason = "max_output_tokens"
	} else if stopReason == ir.StopReasonContentFilter {
		status = "incomplete"
		incompleteReason = "content_filter"
	}

	return &ir.Response{
		SourceProtocol:   ir.ProtocolAnthropic,
		ID:               resp.ID,
		Model:            resp.Model,
		Status:           status,
		IncompleteReason: incompleteReason,
		Candidates: []ir.Candidate{{
			Index:        0,
			Role:         ir.RoleAssistant,
			Content:      parts,
			StopReason:   stopReason,
			StopSequence: stopSeq,
		}},
		Usage:    decodeUsage(resp.Usage),
		RawError: resp.Error,
	}, nil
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
		return nil, fmt.Errorf("anthropic: nil ir.Response")
	}

	out := &Response{
		ID:      resp.ID,
		Type:    "message",
		Role:    "assistant",
		Model:   resp.Model,
		Content: []ContentBlock{},
		Usage:   encodeUsage(resp.Usage),
		Error:   resp.RawError,
	}

	cand := resp.PrimaryCandidate()
	if cand == nil {
		sr := "end_turn"
		out.StopReason = &sr
		return out, nil
	}

	blocks := make([]ContentBlock, 0, len(cand.Content))
	hasToolUse := false
	for _, p := range cand.Content {
		switch p.Type {
		case ir.ContentTypeThinking:
			if p.Thinking != nil {
				text := p.Thinking.Text
				if text == "" && len(p.Thinking.Summary) > 0 {
					text = p.Thinking.Summary[0]
				}
				blocks = append(blocks, ContentBlock{
					Type:      "thinking",
					Thinking:  text,
					Signature: p.Thinking.Signature,
				})
			}
		case ir.ContentTypeRedactedThinking:
			if p.Thinking != nil && p.Thinking.EncryptedContent != "" {
				blocks = append(blocks, ContentBlock{
					Type: "redacted_thinking",
					Data: p.Thinking.EncryptedContent,
				})
			}
		case ir.ContentTypeText, ir.ContentTypeRefusal:
			blocks = append(blocks, ContentBlock{
				Type:      "text",
				Text:      p.Text,
				Citations: encodeCitations(p.Citations),
			})
		case ir.ContentTypeToolCall:
			if p.ToolCall != nil {
				hasToolUse = true
				id := p.ToolCall.CallID
				if id == "" {
					id = p.ToolCall.ID
				}
				blocks = append(blocks, ContentBlock{
					Type:  "tool_use",
					ID:    id,
					Name:  p.ToolCall.Name,
					Input: normalizeJSONObject(p.ToolCall.Arguments),
				})
			}
		case ir.ContentTypeServerToolUse:
			if p.ServerToolUse != nil {
				blocks = append(blocks, ContentBlock{
					Type:  "server_tool_use",
					ID:    p.ServerToolUse.ID,
					Name:  p.ServerToolUse.Name,
					Input: p.ServerToolUse.Input,
				})
			}
		}
	}

	out.Content = blocks
	sr := mapIRStopReasonToAnthropic(cand.StopReason, hasToolUse)
	out.StopReason = &sr
	if cand.StopSequence != "" {
		ss := cand.StopSequence
		out.StopSequence = &ss
	}

	return out, nil
}

func decodeUsage(u *Usage) *ir.Usage {
	if u == nil {
		return nil
	}
	// Anthropic's input_tokens excludes cache_creation_input_tokens and cache_read_input_tokens.
	// Canonical InputTokens represents total prompt tokens (matching OpenAI/Gemini billing semantics),
	// while preserving exact cache_read / cache_write / 5m / 1h breakdown and RawProvider.
	totalInput := u.InputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens
	out := &ir.Usage{
		InputTokens:      totalInput,
		OutputTokens:     u.OutputTokens,
		TotalTokens:      totalInput + u.OutputTokens,
		CacheReadTokens:  u.CacheReadInputTokens,
		CacheWriteTokens: u.CacheCreationInputTokens,
		SourceProtocol:   ir.ProtocolAnthropic,
	}
	if u.CacheCreation != nil {
		out.CacheWrite5mTokens = u.CacheCreation.Ephemeral5mInputTokens
		out.CacheWrite1hTokens = u.CacheCreation.Ephemeral1hInputTokens
		if out.CacheWriteTokens == 0 {
			out.CacheWriteTokens = out.CacheWrite5mTokens + out.CacheWrite1hTokens
		}
	}
	if u.ServerToolUse != nil {
		out.WebSearchRequests = u.ServerToolUse.WebSearchRequests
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
	// Recover non-cached input_tokens for Anthropic wire format.
	uncachedInput := u.InputTokens - u.CacheReadTokens - u.CacheWriteTokens
	if uncachedInput < 0 {
		uncachedInput = u.InputTokens
	}
	out := &Usage{
		InputTokens:              uncachedInput,
		OutputTokens:             u.OutputTokens,
		CacheCreationInputTokens: u.CacheWriteTokens,
		CacheReadInputTokens:     u.CacheReadTokens,
	}
	if u.CacheWrite5mTokens > 0 || u.CacheWrite1hTokens > 0 {
		out.CacheCreation = &CacheCreationUsage{
			Ephemeral5mInputTokens: u.CacheWrite5mTokens,
			Ephemeral1hInputTokens: u.CacheWrite1hTokens,
		}
	}
	if u.WebSearchRequests > 0 {
		out.ServerToolUse = &ServerToolUseUsage{
			WebSearchRequests: u.WebSearchRequests,
		}
	}
	return out
}

func mapStopReasonToIR(reason string) ir.StopReason {
	switch reason {
	case "end_turn":
		return ir.StopReasonEndTurn
	case "max_tokens":
		return ir.StopReasonMaxTokens
	case "tool_use":
		return ir.StopReasonToolUse
	case "stop_sequence":
		return ir.StopReasonStopSequence
	case "refusal":
		return ir.StopReasonContentFilter
	case "pause_turn":
		return ir.StopReasonPauseTurn
	default:
		return ir.StopReasonEndTurn
	}
}

func mapIRStopReasonToAnthropic(reason ir.StopReason, hasToolUse bool) string {
	switch reason {
	case ir.StopReasonMaxTokens, ir.StopReasonIncomplete:
		return "max_tokens"
	case ir.StopReasonToolUse:
		return "tool_use"
	case ir.StopReasonStopSequence:
		return "stop_sequence"
	case ir.StopReasonContentFilter:
		return "refusal"
	case ir.StopReasonPauseTurn:
		return "pause_turn"
	default:
		if hasToolUse {
			return "tool_use"
		}
		return "end_turn"
	}
}
