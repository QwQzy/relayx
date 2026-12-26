package chat

import "encoding/json"

// StreamChunk represents a single chat.completion.chunk SSE payload.
type StreamChunk struct {
	ID                string          `json:"id"`
	Object            string          `json:"object"`
	Created           int64           `json:"created"`
	Model             string          `json:"model"`
	ServiceTier       string          `json:"service_tier,omitempty"`
	SystemFingerprint string          `json:"system_fingerprint,omitempty"`
	Choices           []StreamChoice  `json:"choices"`
	Usage             *Usage          `json:"usage,omitempty"`
	Error             json.RawMessage `json:"error,omitempty"`
}

// StreamChoice represents one streamed choice delta.
type StreamChoice struct {
	Index        int             `json:"index"`
	Delta        StreamDelta     `json:"delta"`
	Logprobs     json.RawMessage `json:"logprobs,omitempty"`
	FinishReason *string         `json:"finish_reason"`
}

// StreamDelta represents incremental message fields in a Chat Completions chunk.
type StreamDelta struct {
	Role             string           `json:"role,omitempty"`
	Content          *string          `json:"content,omitempty"`
	Refusal          *string          `json:"refusal,omitempty"`
	Audio            *AudioOutput     `json:"audio,omitempty"`
	ReasoningContent *string          `json:"reasoning_content,omitempty"`
	ToolCalls        []StreamToolCall `json:"tool_calls,omitempty"`
	Annotations      []Annotation     `json:"annotations,omitempty"`
}

// StreamToolCall carries indexed incremental tool call deltas.
type StreamToolCall struct {
	Index    int               `json:"index"`
	ID       string            `json:"id,omitempty"`
	Type     string            `json:"type,omitempty"`
	Function *FunctionCallBody `json:"function,omitempty"`
	Custom   *CustomCallBody   `json:"custom,omitempty"`
}
