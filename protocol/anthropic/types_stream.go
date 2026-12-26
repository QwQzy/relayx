package anthropic

// StreamEvent represents any Anthropic Messages SSE event payload:
// message_start, content_block_start, content_block_delta, content_block_stop,
// message_delta, message_stop, ping, error.
type StreamEvent struct {
	Type         string        `json:"type"`
	Index        *int          `json:"index,omitempty"`
	Message      *Response     `json:"message,omitempty"`
	ContentBlock *ContentBlock `json:"content_block,omitempty"`
	Delta        *StreamDelta  `json:"delta,omitempty"`
	Usage        *Usage        `json:"usage,omitempty"`
	Error        *APIError     `json:"error,omitempty"`
}

// StreamDelta models both content_block_delta.delta and message_delta.delta.
type StreamDelta struct {
	Type         string    `json:"type,omitempty"` // text_delta, thinking_delta, signature_delta, input_json_delta, citations_delta
	Text         string    `json:"text,omitempty"`
	Thinking     string    `json:"thinking,omitempty"`
	Signature    string    `json:"signature,omitempty"`
	PartialJSON  string    `json:"partial_json,omitempty"`
	Citation     *Citation `json:"citation,omitempty"`
	StopReason   *string   `json:"stop_reason,omitempty"`
	StopSequence *string   `json:"stop_sequence,omitempty"`
}

// APIError represents an Anthropic SSE error payload.
type APIError struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}
