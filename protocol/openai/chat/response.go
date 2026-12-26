package chat

import (
	"fmt"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
	"github.com/qwqzy/relayx/protocol/openai"
)

func (a *Adapter) DecodeResponseBytes(c *protocol.ConvertContext, data []byte) (*ir.Response, error) {
	var resp Response
	if err := codec.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("openai/chat: unmarshal response: %w", err)
	}
	return a.DecodeResponse(c, &resp)
}

func (a *Adapter) DecodeResponse(c *protocol.ConvertContext, v any) (*ir.Response, error) {
	resp, ok := v.(*Response)
	if !ok || resp == nil {
		return nil, fmt.Errorf("openai/chat: expected *chat.Response, got %T", v)
	}

	out := &ir.Response{
		SourceProtocol:    ir.ProtocolOpenAIChat,
		ID:                resp.ID,
		Model:             resp.Model,
		CreatedAt:         resp.Created,
		Status:            "completed",
		SystemFingerprint: resp.SystemFingerprint,
		ServiceTier:       resp.ServiceTier,
		RawError:          resp.Error,
	}

	if resp.Usage != nil {
		out.Usage = decodeUsage(resp.Usage)
	}

	out.Candidates = make([]ir.Candidate, 0, len(resp.Choices))
	for _, ch := range resp.Choices {
		parts := decodeMessageParts(ch.Message, c)
		stop := openai.MapChatFinishReasonToIR(ch.FinishReason)
		if stop == ir.StopReasonUnknown && hasToolCalls(parts) {
			stop = ir.StopReasonToolUse
		}
		if stop == ir.StopReasonMaxTokens {
			out.Status = "incomplete"
			out.IncompleteReason = "max_output_tokens"
		}
		out.Candidates = append(out.Candidates, ir.Candidate{
			Index:      ch.Index,
			Role:       ir.RoleAssistant,
			Content:    parts,
			StopReason: stop,
			Logprobs:   ch.Logprobs,
		})
	}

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
		return nil, fmt.Errorf("openai/chat: nil ir.Response")
	}

	out := &Response{
		ID:                resp.ID,
		Object:            "chat.completion",
		Created:           resp.CreatedAt,
		Model:             resp.Model,
		ServiceTier:       resp.ServiceTier,
		SystemFingerprint: resp.SystemFingerprint,
		Choices:           make([]Choice, 0, len(resp.Candidates)),
		Usage:             encodeUsage(resp.Usage),
		Error:             resp.RawError,
	}

	for _, cand := range resp.Candidates {
		msg, err := encodePartsAsMessage("assistant", "", cand.Content, c)
		if err != nil {
			return nil, err
		}
		finish := openai.MapIRStopReasonToChat(cand.StopReason)
		if finish == "stop" && len(msg.ToolCalls) > 0 {
			finish = "tool_calls"
		}
		out.Choices = append(out.Choices, Choice{
			Index:        cand.Index,
			Message:      msg,
			Logprobs:     cand.Logprobs,
			FinishReason: finish,
		})
	}

	return out, nil
}

func decodeUsage(u *Usage) *ir.Usage {
	if u == nil {
		return nil
	}
	out := &ir.Usage{
		InputTokens:    u.PromptTokens,
		OutputTokens:   u.CompletionTokens,
		TotalTokens:    u.TotalTokens,
		SourceProtocol: ir.ProtocolOpenAIChat,
	}
	if u.PromptTokensDetails != nil {
		out.CacheReadTokens = u.PromptTokensDetails.CachedTokens
		out.InputAudioTokens = u.PromptTokensDetails.AudioTokens
	}
	if u.CompletionTokensDetails != nil {
		out.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
		out.OutputAudioTokens = u.CompletionTokensDetails.AudioTokens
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
		PromptTokens:     u.InputTokens,
		CompletionTokens: u.OutputTokens,
		TotalTokens:      total,
	}
	if u.CacheReadTokens > 0 || u.InputAudioTokens > 0 {
		out.PromptTokensDetails = &openai.PromptTokensDetails{
			CachedTokens: u.CacheReadTokens,
			AudioTokens:  u.InputAudioTokens,
		}
	}
	if u.ReasoningTokens > 0 || u.OutputAudioTokens > 0 {
		out.CompletionTokensDetails = &openai.CompletionTokensDetails{
			ReasoningTokens: u.ReasoningTokens,
			AudioTokens:     u.OutputAudioTokens,
		}
	}
	return out
}

func hasToolCalls(parts []ir.ContentPart) bool {
	for i := range parts {
		if parts[i].Type == ir.ContentTypeToolCall {
			return true
		}
	}
	return false
}
