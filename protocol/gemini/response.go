package gemini

import (
	"fmt"
	"strings"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

func (a *Adapter) DecodeResponseBytes(c *protocol.ConvertContext, data []byte) (*ir.Response, error) {
	var resp Response
	if err := codec.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("gemini: unmarshal response: %w", err)
	}
	return a.DecodeResponse(c, &resp)
}

func (a *Adapter) DecodeResponse(c *protocol.ConvertContext, v any) (*ir.Response, error) {
	resp, ok := v.(*Response)
	if !ok || resp == nil {
		return nil, fmt.Errorf("gemini: expected *gemini.Response, got %T", v)
	}

	out := &ir.Response{
		SourceProtocol: ir.ProtocolGemini,
		ID:             resp.ResponseID,
		Model:          resp.ModelVersion,
		Status:         "completed",
		Usage:          decodeUsage(resp.UsageMetadata),
		RawError:       resp.Error,
	}

	out.Candidates = make([]ir.Candidate, 0, len(resp.Candidates))
	for i, cand := range resp.Candidates {
		var parts []ir.ContentPart
		hasToolCall := false
		if cand.Content != nil {
			parts = make([]ir.ContentPart, 0, len(cand.Content.Parts))
			for j, p := range cand.Content.Parts {
				decoded := decodePart(p, c)
				if decoded.Type == ir.ContentTypeToolCall && decoded.ToolCall != nil {
					hasToolCall = true
					if decoded.ToolCall.ID == "" {
						genID := fmt.Sprintf("call_%d_%d", i, j)
						decoded.ToolCall.ID = genID
						decoded.ToolCall.CallID = genID
					}
				}
				parts = append(parts, decoded)
			}
		}

		gm := decodeGrounding(cand.GroundingMetadata)
		if gm != nil && len(gm.Citations) > 0 {
			for k := range parts {
				if parts[k].Type == ir.ContentTypeText {
					parts[k].Citations = append(parts[k].Citations, gm.Citations...)
					break
				}
			}
		}

		stop := mapFinishReasonToIR(cand.FinishReason, hasToolCall)
		if stop == ir.StopReasonMaxTokens {
			out.Status = "incomplete"
			out.IncompleteReason = "max_output_tokens"
		} else if stop == ir.StopReasonContentFilter {
			out.Status = "incomplete"
			out.IncompleteReason = "content_filter"
		}

		out.Candidates = append(out.Candidates, ir.Candidate{
			Index:             cand.Index,
			Role:              ir.RoleAssistant,
			Content:           parts,
			StopReason:        stop,
			Logprobs:          cand.LogprobsResult,
			GroundingMetadata: gm,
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
		return nil, fmt.Errorf("gemini: nil ir.Response")
	}

	out := &Response{
		ResponseID:    resp.ID,
		ModelVersion:  resp.Model,
		Candidates:    make([]Candidate, 0, len(resp.Candidates)),
		UsageMetadata: encodeUsage(resp.Usage),
		Error:         resp.RawError,
	}

	for _, cand := range resp.Candidates {
		parts, err := encodeParts(cand.Content, nil, c)
		if err != nil {
			return nil, err
		}
		out.Candidates = append(out.Candidates, Candidate{
			Index:             cand.Index,
			Content:           &Content{Role: "model", Parts: parts},
			FinishReason:      mapIRStopReasonToGemini(cand.StopReason),
			GroundingMetadata: encodeGrounding(cand.GroundingMetadata, cand.Content),
			LogprobsResult:    cand.Logprobs,
		})
	}

	return out, nil
}

func decodeUsage(u *UsageMetadata) *ir.Usage {
	if u == nil {
		return nil
	}
	// Gemini's candidatesTokenCount excludes thoughtsTokenCount; include both in canonical OutputTokens
	// while keeping ReasoningTokens separated so downstream protocols and billing get exact numbers.
	outputTokens := u.CandidatesTokenCount + u.ThoughtsTokenCount
	total := u.TotalTokenCount
	if total == 0 {
		total = u.PromptTokenCount + outputTokens
	}
	out := &ir.Usage{
		InputTokens:     u.PromptTokenCount,
		OutputTokens:    outputTokens,
		TotalTokens:     total,
		CacheReadTokens: u.CachedContentTokenCount,
		ReasoningTokens: u.ThoughtsTokenCount,
		SourceProtocol:  ir.ProtocolGemini,
	}
	for _, d := range u.PromptTokensDetails {
		switch strings.ToUpper(d.Modality) {
		case "TEXT":
			out.InputTextTokens += d.TokenCount
		case "IMAGE":
			out.InputImageTokens += d.TokenCount
		case "AUDIO":
			out.InputAudioTokens += d.TokenCount
		}
	}
	for _, d := range u.CandidatesTokensDetails {
		switch strings.ToUpper(d.Modality) {
		case "TEXT":
			out.OutputTextTokens += d.TokenCount
		case "IMAGE":
			out.OutputImageTokens += d.TokenCount
		case "AUDIO":
			out.OutputAudioTokens += d.TokenCount
		}
	}
	if raw, err := codec.Marshal(u); err == nil {
		out.RawProvider = raw
	}
	return out
}

func encodeUsage(u *ir.Usage) *UsageMetadata {
	if u == nil {
		return nil
	}
	candTokens := u.OutputTokens - u.ReasoningTokens
	if candTokens < 0 {
		candTokens = u.OutputTokens
	}
	total := u.TotalTokens
	if total == 0 {
		total = u.InputTokens + u.OutputTokens
	}
	return &UsageMetadata{
		PromptTokenCount:        u.InputTokens,
		CandidatesTokenCount:    candTokens,
		ThoughtsTokenCount:      u.ReasoningTokens,
		CachedContentTokenCount: u.CacheReadTokens,
		TotalTokenCount:         total,
	}
}

func decodeGrounding(gm *GroundingMetadata) *ir.GroundingMetadata {
	if gm == nil {
		return nil
	}
	out := &ir.GroundingMetadata{
		WebSearchQueries: append([]string(nil), gm.WebSearchQueries...),
	}
	for _, ch := range gm.GroundingChunks {
		if ch.Web != nil && ch.Web.URI != "" {
			out.Citations = append(out.Citations, ir.Citation{
				Type:  "url_citation",
				URL:   ch.Web.URI,
				Title: ch.Web.Title,
			})
		}
	}
	if raw, err := codec.Marshal(gm); err == nil {
		out.Raw = raw
	}
	return out
}

func encodeGrounding(gm *ir.GroundingMetadata, parts []ir.ContentPart) *GroundingMetadata {
	if gm == nil {
		var chunks []GroundingChunk
		for _, p := range parts {
			for _, cit := range p.Citations {
				if cit.URL != "" {
					chunks = append(chunks, GroundingChunk{
						Web: &GroundingWeb{URI: cit.URL, Title: cit.Title},
					})
				}
			}
		}
		if len(chunks) == 0 {
			return nil
		}
		return &GroundingMetadata{GroundingChunks: chunks}
	}
	out := &GroundingMetadata{
		WebSearchQueries: append([]string(nil), gm.WebSearchQueries...),
	}
	for _, cit := range gm.Citations {
		if cit.URL != "" {
			out.GroundingChunks = append(out.GroundingChunks, GroundingChunk{
				Web: &GroundingWeb{URI: cit.URL, Title: cit.Title},
			})
		}
	}
	return out
}

func mapFinishReasonToIR(reason string, hasToolCall bool) ir.StopReason {
	switch strings.ToUpper(reason) {
	case "MAX_TOKENS":
		return ir.StopReasonMaxTokens
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII":
		return ir.StopReasonContentFilter
	case "STOP":
		if hasToolCall {
			return ir.StopReasonToolUse
		}
		return ir.StopReasonEndTurn
	case "":
		if hasToolCall {
			return ir.StopReasonToolUse
		}
		return ir.StopReasonUnknown
	default:
		return ir.StopReasonEndTurn
	}
}

func mapIRStopReasonToGemini(reason ir.StopReason) string {
	switch reason {
	case ir.StopReasonMaxTokens, ir.StopReasonIncomplete:
		return "MAX_TOKENS"
	case ir.StopReasonContentFilter:
		return "SAFETY"
	default:
		return "STOP"
	}
}
