package openai

import "github.com/qwqzy/relayx/ir"

// Shared OpenAI token usage structures used by both Chat Completions and Responses APIs
// (with distinct field naming handled cleanly by each protocol package).

// PromptTokensDetails breaks down prompt/input tokens for Chat Completions.
type PromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
	AudioTokens  int `json:"audio_tokens,omitempty"`
}

// CompletionTokensDetails breaks down completion/output tokens for Chat Completions.
type CompletionTokensDetails struct {
	ReasoningTokens          int `json:"reasoning_tokens,omitempty"`
	AudioTokens              int `json:"audio_tokens,omitempty"`
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
}

// InputTokensDetails breaks down input tokens for Responses API.
type InputTokensDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
}

// OutputTokensDetails breaks down output tokens for Responses API.
type OutputTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// MapChatFinishReasonToIR maps an OpenAI Chat Completions finish_reason to ir.StopReason.
func MapChatFinishReasonToIR(reason string) ir.StopReason {
	switch reason {
	case "stop":
		return ir.StopReasonEndTurn
	case "length":
		return ir.StopReasonMaxTokens
	case "tool_calls", "function_call":
		return ir.StopReasonToolUse
	case "content_filter":
		return ir.StopReasonContentFilter
	default:
		return ir.StopReasonUnknown
	}
}

// MapIRStopReasonToChat maps an ir.StopReason to OpenAI Chat Completions finish_reason.
func MapIRStopReasonToChat(reason ir.StopReason) string {
	switch reason {
	case ir.StopReasonEndTurn, ir.StopReasonStopSequence, ir.StopReasonPauseTurn:
		return "stop"
	case ir.StopReasonMaxTokens, ir.StopReasonIncomplete:
		return "length"
	case ir.StopReasonToolUse:
		return "tool_calls"
	case ir.StopReasonContentFilter:
		return "content_filter"
	default:
		return "stop"
	}
}
