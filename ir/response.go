package ir

import "encoding/json"

// StopReason normalizes completion termination reasons across all four protocols.
type StopReason string

const (
	StopReasonUnknown       StopReason = ""
	StopReasonEndTurn       StopReason = "end_turn"       // OpenAI "stop", Claude "end_turn", Gemini "STOP"
	StopReasonMaxTokens     StopReason = "max_tokens"     // OpenAI "length", Claude "max_tokens", Gemini "MAX_TOKENS"
	StopReasonToolUse       StopReason = "tool_use"       // OpenAI "tool_calls", Claude "tool_use", Gemini functionCall
	StopReasonStopSequence  StopReason = "stop_sequence"  // Claude "stop_sequence"
	StopReasonContentFilter StopReason = "content_filter" // OpenAI "content_filter", Claude "refusal", Gemini "SAFETY"/"RECITATION"
	StopReasonPauseTurn     StopReason = "pause_turn"     // Claude "pause_turn"
	StopReasonIncomplete    StopReason = "incomplete"     // OpenAI Responses "incomplete"
)

// Usage captures normalized token accounting across all protocols without losing
// provider-specific billing breakdowns (e.g., Anthropic 5m vs 1h cache writes).
type Usage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	TotalTokens  int `json:"total_tokens"`

	// Cache accounting
	CacheReadTokens    int `json:"cache_read_tokens,omitempty"`
	CacheWriteTokens   int `json:"cache_write_tokens,omitempty"`
	CacheWrite5mTokens int `json:"cache_write_5m_tokens,omitempty"`
	CacheWrite1hTokens int `json:"cache_write_1h_tokens,omitempty"`

	// Reasoning & modality breakdown
	ReasoningTokens   int `json:"reasoning_tokens,omitempty"`
	InputTextTokens   int `json:"input_text_tokens,omitempty"`
	InputImageTokens  int `json:"input_image_tokens,omitempty"`
	InputAudioTokens  int `json:"input_audio_tokens,omitempty"`
	OutputTextTokens  int `json:"output_text_tokens,omitempty"`
	OutputAudioTokens int `json:"output_audio_tokens,omitempty"`
	OutputImageTokens int `json:"output_image_tokens,omitempty"`

	// Server-side tool invocations (e.g., Anthropic web_search_requests)
	WebSearchRequests int `json:"web_search_requests,omitempty"`

	// Original provider-native usage payload for exact billing reconciliation.
	SourceProtocol Protocol        `json:"source_protocol,omitempty"`
	RawProvider    json.RawMessage `json:"raw_provider,omitempty"`
}

// MergeNonZero overlays non-zero fields from incoming onto u without erasing positive counts.
func (u *Usage) MergeNonZero(incoming *Usage) {
	if u == nil || incoming == nil {
		return
	}
	if incoming.InputTokens > 0 {
		u.InputTokens = incoming.InputTokens
	}
	if incoming.OutputTokens > 0 {
		u.OutputTokens = incoming.OutputTokens
	}
	if incoming.TotalTokens > 0 {
		u.TotalTokens = incoming.TotalTokens
	}
	if incoming.CacheReadTokens > 0 {
		u.CacheReadTokens = incoming.CacheReadTokens
	}
	if incoming.CacheWriteTokens > 0 {
		u.CacheWriteTokens = incoming.CacheWriteTokens
	}
	if incoming.CacheWrite5mTokens > 0 {
		u.CacheWrite5mTokens = incoming.CacheWrite5mTokens
	}
	if incoming.CacheWrite1hTokens > 0 {
		u.CacheWrite1hTokens = incoming.CacheWrite1hTokens
	}
	if incoming.ReasoningTokens > 0 {
		u.ReasoningTokens = incoming.ReasoningTokens
	}
	if incoming.InputTextTokens > 0 {
		u.InputTextTokens = incoming.InputTextTokens
	}
	if incoming.InputImageTokens > 0 {
		u.InputImageTokens = incoming.InputImageTokens
	}
	if incoming.InputAudioTokens > 0 {
		u.InputAudioTokens = incoming.InputAudioTokens
	}
	if incoming.OutputTextTokens > 0 {
		u.OutputTextTokens = incoming.OutputTextTokens
	}
	if incoming.OutputAudioTokens > 0 {
		u.OutputAudioTokens = incoming.OutputAudioTokens
	}
	if incoming.OutputImageTokens > 0 {
		u.OutputImageTokens = incoming.OutputImageTokens
	}
	if incoming.WebSearchRequests > 0 {
		u.WebSearchRequests = incoming.WebSearchRequests
	}
	if incoming.SourceProtocol != "" {
		u.SourceProtocol = incoming.SourceProtocol
	}
	if len(incoming.RawProvider) > 0 {
		u.RawProvider = incoming.RawProvider
	}
	if sum := u.InputTokens + u.OutputTokens; sum > u.TotalTokens {
		u.TotalTokens = sum
	}
}

// GroundingMetadata preserves search grounding chunks and queries (Gemini / web search).
type GroundingMetadata struct {
	WebSearchQueries []string        `json:"web_search_queries,omitempty"`
	Citations        []Citation      `json:"citations,omitempty"`
	Raw              json.RawMessage `json:"raw,omitempty"`
}

// Candidate represents a single generated choice/candidate.
type Candidate struct {
	Index             int                `json:"index"`
	Role              Role               `json:"role,omitempty"`
	Content           []ContentPart      `json:"content,omitempty"`
	StopReason        StopReason         `json:"stop_reason,omitempty"`
	StopSequence      string             `json:"stop_sequence,omitempty"`
	Logprobs          json.RawMessage    `json:"logprobs,omitempty"`
	GroundingMetadata *GroundingMetadata `json:"grounding_metadata,omitempty"`
}

// Response is the canonical superset representation of a non-streaming model response.
type Response struct {
	SourceProtocol Protocol `json:"source_protocol,omitempty"`

	ID                string          `json:"id,omitempty"`
	Model             string          `json:"model,omitempty"`
	CreatedAt         int64           `json:"created_at,omitempty"`
	Status            string          `json:"status,omitempty"` // completed, incomplete, failed
	IncompleteReason  string          `json:"incomplete_reason,omitempty"`
	SystemFingerprint string          `json:"system_fingerprint,omitempty"`
	ServiceTier       string          `json:"service_tier,omitempty"`
	Candidates        []Candidate     `json:"candidates,omitempty"`
	Usage             *Usage          `json:"usage,omitempty"`
	RawError          json.RawMessage `json:"raw_error,omitempty"`
}

// PrimaryCandidate returns a pointer to the first candidate, or nil if empty.
func (r *Response) PrimaryCandidate() *Candidate {
	if r == nil || len(r.Candidates) == 0 {
		return nil
	}
	return &r.Candidates[0]
}
