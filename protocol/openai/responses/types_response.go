package responses

import (
	"encoding/json"

	"github.com/qwqzy/relayx/protocol/openai"
)

// Response represents a non-streaming OpenAI Responses API object.
type Response struct {
	ID                string             `json:"id"`
	Object            string             `json:"object"`
	CreatedAt         int64              `json:"created_at"`
	Status            string             `json:"status"`
	Model             string             `json:"model"`
	Output            []OutputItem       `json:"output"`
	Usage             *Usage             `json:"usage,omitempty"`
	Error             json.RawMessage    `json:"error,omitempty"`
	IncompleteDetails *IncompleteDetails `json:"incomplete_details,omitempty"`
	ServiceTier       string             `json:"service_tier,omitempty"`
	Reasoning         *ReasoningConfig   `json:"reasoning,omitempty"`
	Text              *TextConfig        `json:"text,omitempty"`
}

type IncompleteDetails struct {
	Reason string `json:"reason,omitempty"`
}

// OutputItem represents an entry inside Response.Output.
type OutputItem struct {
	Type   string `json:"type"` // message, reasoning, function_call, custom_tool_call, web_search_call, ...
	ID     string `json:"id,omitempty"`
	Status string `json:"status,omitempty"`
	Role   string `json:"role,omitempty"`

	// message content
	Content []ContentItem `json:"content,omitempty"`

	// reasoning
	Summary          []SummaryText `json:"summary,omitempty"`
	EncryptedContent string        `json:"encrypted_content,omitempty"`

	// function_call / custom_tool_call
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Input     string `json:"input,omitempty"`

	// hosted tool call (web_search_call, image_generation_call, etc.)
	Action        json.RawMessage `json:"action,omitempty"`
	Result        string          `json:"result,omitempty"`        // image_generation_call base64 image
	OutputFormat  string          `json:"output_format,omitempty"` // png, jpeg, webp
	RevisedPrompt string          `json:"revised_prompt,omitempty"`
}

// Usage represents OpenAI Responses token usage.
type Usage struct {
	InputTokens         int                         `json:"input_tokens"`
	InputTokensDetails  *openai.InputTokensDetails  `json:"input_tokens_details,omitempty"`
	OutputTokens        int                         `json:"output_tokens"`
	OutputTokensDetails *openai.OutputTokensDetails `json:"output_tokens_details,omitempty"`
	TotalTokens         int                         `json:"total_tokens"`
}
