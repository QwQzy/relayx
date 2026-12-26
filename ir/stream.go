package ir

// StreamEventType classifies canonical streaming events emitted by StreamDecoder
// and consumed by StreamEncoder.
type StreamEventType string

const (
	// StreamEventMessageStart marks the beginning of a streamed response (id, model, initial usage).
	StreamEventMessageStart StreamEventType = "message_start"
	// StreamEventBlockStart opens a content block (text, thinking, tool_call, server_tool_use, etc.).
	StreamEventBlockStart StreamEventType = "block_start"
	// StreamEventTextDelta carries incremental assistant text.
	StreamEventTextDelta StreamEventType = "text_delta"
	// StreamEventThinkingDelta carries incremental reasoning/thinking text.
	StreamEventThinkingDelta StreamEventType = "thinking_delta"
	// StreamEventThinkingSummaryDelta carries incremental reasoning summary text (OpenAI Responses).
	StreamEventThinkingSummaryDelta StreamEventType = "thinking_summary_delta"
	// StreamEventSignatureDelta carries incremental thinking signature bytes (Anthropic / Gemini).
	StreamEventSignatureDelta StreamEventType = "signature_delta"
	// StreamEventRefusalDelta carries incremental refusal text.
	StreamEventRefusalDelta StreamEventType = "refusal_delta"
	// StreamEventToolCallDelta carries incremental tool call JSON arguments (or custom tool input).
	StreamEventToolCallDelta StreamEventType = "tool_call_delta"
	// StreamEventCitationDelta carries a citation/annotation attached to the active block.
	StreamEventCitationDelta StreamEventType = "citation_delta"
	// StreamEventMediaDelta carries a generated multimodal output chunk (e.g., inline image or audio chunk).
	StreamEventMediaDelta StreamEventType = "media_delta"
	// StreamEventServerToolResult carries the output of a provider-executed tool (e.g., Anthropic web_search_tool_result).
	StreamEventServerToolResult StreamEventType = "server_tool_result"
	// StreamEventBlockStop closes the active content block.
	StreamEventBlockStop StreamEventType = "block_stop"
	// StreamEventUsage carries incremental or final token usage.
	StreamEventUsage StreamEventType = "usage"
	// StreamEventMessageDelta carries top-level response updates (stop_reason, stop_sequence, grounding).
	StreamEventMessageDelta StreamEventType = "message_delta"
	// StreamEventMessageStop marks clean completion of the stream.
	StreamEventMessageStop StreamEventType = "message_stop"
	// StreamEventError carries a mid-stream protocol error.
	StreamEventError StreamEventType = "error"
)

// StreamError models a structured mid-stream error.
type StreamError struct {
	Type    string `json:"type,omitempty"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message"`
}

// StreamEvent is a single canonical event flowing between a source StreamDecoder
// and a target StreamEncoder.
type StreamEvent struct {
	Type StreamEventType `json:"type"`

	// Message-level metadata (populated on MessageStart / MessageDelta).
	ID           string     `json:"id,omitempty"`
	Model        string     `json:"model,omitempty"`
	CreatedAt    int64      `json:"created_at,omitempty"`
	ServiceTier  string     `json:"service_tier,omitempty"`
	StopReason   StopReason `json:"stop_reason,omitempty"`
	StopSequence string     `json:"stop_sequence,omitempty"`

	// Candidate / block addressing.
	CandidateIndex int         `json:"candidate_index,omitempty"`
	BlockIndex     int         `json:"block_index,omitempty"`
	BlockType      ContentType `json:"block_type,omitempty"`

	// Block start metadata or delta payload.
	Text             string `json:"text,omitempty"`
	Signature        string `json:"signature,omitempty"`
	EncryptedContent string `json:"encrypted_content,omitempty"`

	// Tool call start & argument delta fields.
	ToolCallID   string `json:"tool_call_id,omitempty"`
	ToolItemID   string `json:"tool_item_id,omitempty"` // OpenAI Responses item id
	ToolName     string `json:"tool_name,omitempty"`
	ToolArgs     string `json:"tool_args,omitempty"` // Incremental JSON / custom input fragment
	ToolIsCustom bool   `json:"tool_is_custom,omitempty"`

	// Rich block payloads (ServerToolUse, ServerToolResult, Citation, Grounding, Multimodal).
	Part              *ContentPart       `json:"part,omitempty"`
	Media             *MediaSource       `json:"media,omitempty"`
	Citation          *Citation          `json:"citation,omitempty"`
	GroundingMetadata *GroundingMetadata `json:"grounding_metadata,omitempty"`

	// Usage & errors.
	Usage *Usage       `json:"usage,omitempty"`
	Error *StreamError `json:"error,omitempty"`
}
