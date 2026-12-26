package anthropic

import "encoding/json"

// Response represents a non-streaming POST /v1/messages response body.
type Response struct {
	ID           string          `json:"id"`
	Type         string          `json:"type"` // "message"
	Role         string          `json:"role"` // "assistant"
	Model        string          `json:"model"`
	Content      []ContentBlock  `json:"content"`
	StopReason   *string         `json:"stop_reason"`
	StopSequence *string         `json:"stop_sequence"`
	Usage        *Usage          `json:"usage,omitempty"`
	Error        json.RawMessage `json:"error,omitempty"`
}

// Usage represents Anthropic token usage including 5m/1h prompt cache breakdown.
type Usage struct {
	InputTokens              int                 `json:"input_tokens"`
	OutputTokens             int                 `json:"output_tokens"`
	CacheCreationInputTokens int                 `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int                 `json:"cache_read_input_tokens,omitempty"`
	CacheCreation            *CacheCreationUsage `json:"cache_creation,omitempty"`
	ServerToolUse            *ServerToolUseUsage `json:"server_tool_use,omitempty"`
	ServiceTier              string              `json:"service_tier,omitempty"`
}

type CacheCreationUsage struct {
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
}

type ServerToolUseUsage struct {
	WebSearchRequests int `json:"web_search_requests,omitempty"`
}
