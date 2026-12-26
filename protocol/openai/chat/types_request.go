package chat

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/qwqzy/relayx/codec"
)

// Request represents a POST /v1/chat/completions request body.
type Request struct {
	Model               string            `json:"model"`
	Messages            []Message         `json:"messages"`
	MaxTokens           *int              `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int              `json:"max_completion_tokens,omitempty"`
	Temperature         *float64          `json:"temperature,omitempty"`
	TopP                *float64          `json:"top_p,omitempty"`
	N                   *int              `json:"n,omitempty"`
	Stream              bool              `json:"stream,omitempty"`
	StreamOptions       *StreamOptions    `json:"stream_options,omitempty"`
	Stop                *Stop             `json:"stop,omitempty"`
	PresencePenalty     *float64          `json:"presence_penalty,omitempty"`
	FrequencyPenalty    *float64          `json:"frequency_penalty,omitempty"`
	LogitBias           json.RawMessage   `json:"logit_bias,omitempty"`
	Logprobs            *bool             `json:"logprobs,omitempty"`
	TopLogprobs         *int              `json:"top_logprobs,omitempty"`
	Seed                *int64            `json:"seed,omitempty"`
	User                string            `json:"user,omitempty"`
	SafetyIdentifier    string            `json:"safety_identifier,omitempty"`
	ReasoningEffort     string            `json:"reasoning_effort,omitempty"`
	Verbosity           string            `json:"verbosity,omitempty"`
	ResponseFormat      *ResponseFormat   `json:"response_format,omitempty"`
	Tools               []Tool            `json:"tools,omitempty"`
	ToolChoice          json.RawMessage   `json:"tool_choice,omitempty"`
	ParallelToolCalls   *bool             `json:"parallel_tool_calls,omitempty"`
	WebSearchOptions    *WebSearchOptions `json:"web_search_options,omitempty"`
	Store               *bool             `json:"store,omitempty"`
	Metadata            map[string]string `json:"metadata,omitempty"`
	ServiceTier         string            `json:"service_tier,omitempty"`
	PromptCacheKey      string            `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention string           `json:"prompt_cache_retention,omitempty"`
	Modalities          []string          `json:"modalities,omitempty"`
	Audio               json.RawMessage   `json:"audio,omitempty"`
	Prediction          json.RawMessage   `json:"prediction,omitempty"`
}

// StreamOptions configures streaming behavior for Chat Completions.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// Stop handles Chat Completions' union stop parameter (string or []string).
type Stop struct {
	Values []string
}

func (s Stop) MarshalJSON() ([]byte, error) {
	if len(s.Values) == 0 {
		return []byte("null"), nil
	}
	if len(s.Values) == 1 {
		return codec.Marshal(s.Values[0])
	}
	return codec.Marshal(s.Values)
}

func (s *Stop) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		s.Values = nil
		return nil
	}
	if trimmed[0] == '"' {
		var single string
		if err := codec.Unmarshal(trimmed, &single); err != nil {
			return err
		}
		s.Values = []string{single}
		return nil
	}
	var list []string
	if err := codec.Unmarshal(trimmed, &list); err != nil {
		return fmt.Errorf("chat: invalid stop field: %w", err)
	}
	s.Values = list
	return nil
}

// MessageContent handles Chat Completions message content (either a string or []ContentPart).
type MessageContent struct {
	Text  *string
	Parts []ContentPart
}

func StringContent(s string) MessageContent {
	return MessageContent{Text: &s}
}

func PartsContent(parts []ContentPart) MessageContent {
	return MessageContent{Parts: parts}
}

func (c MessageContent) IsEmpty() bool {
	return c.Text == nil && len(c.Parts) == 0
}

func (c MessageContent) MarshalJSON() ([]byte, error) {
	if len(c.Parts) > 0 {
		return codec.Marshal(c.Parts)
	}
	if c.Text != nil {
		return codec.Marshal(*c.Text)
	}
	return []byte("null"), nil
}

func (c *MessageContent) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		c.Text = nil
		c.Parts = nil
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := codec.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		c.Text = &s
		c.Parts = nil
		return nil
	}
	if trimmed[0] == '[' {
		var parts []ContentPart
		if err := codec.Unmarshal(trimmed, &parts); err != nil {
			return err
		}
		c.Parts = parts
		c.Text = nil
		return nil
	}
	return fmt.Errorf("chat: unsupported message content JSON: %s", string(trimmed))
}

// Message represents a single message in Chat Completions.
type Message struct {
	Role             string         `json:"role"`
	Content          MessageContent `json:"content"`
	Name             string         `json:"name,omitempty"`
	Refusal          *string        `json:"refusal,omitempty"`
	Audio            *AudioOutput   `json:"audio,omitempty"`
	ReasoningContent string         `json:"reasoning_content,omitempty"` // DeepSeek/vLLM/OpenAI-compat reasoning extension
	ToolCalls        []ToolCall     `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
	Annotations      []Annotation   `json:"annotations,omitempty"`
}

// AudioOutput represents generated audio returned on a Chat Completions assistant message.
type AudioOutput struct {
	ID         string `json:"id,omitempty"`
	Data       string `json:"data,omitempty"`
	ExpiresAt  int64  `json:"expires_at,omitempty"`
	Transcript string `json:"transcript,omitempty"`
}

// ContentPart represents a structured content element inside a message.
type ContentPart struct {
	Type       string      `json:"type"`
	Text       string      `json:"text,omitempty"`
	Refusal    string      `json:"refusal,omitempty"`
	ImageURL   *ImageURL   `json:"image_url,omitempty"`
	VideoURL   *VideoURL   `json:"video_url,omitempty"`
	InputAudio *InputAudio `json:"input_audio,omitempty"`
	File       *FilePart   `json:"file,omitempty"`
}

type ImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"`
}

type VideoURL struct {
	URL string `json:"url"`
}

type InputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

type FilePart struct {
	FileID   string `json:"file_id,omitempty"`
	FileData string `json:"file_data,omitempty"`
	FileURL  string `json:"file_url,omitempty"`
	Filename string `json:"filename,omitempty"`
}

// Tool represents a tool definition in Chat Completions.
type Tool struct {
	Type     string       `json:"type"` // "function" or "custom"
	Function *FunctionDef `json:"function,omitempty"`
	Custom   *CustomDef   `json:"custom,omitempty"`
}

type FunctionDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

type CustomDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Format      json.RawMessage `json:"format,omitempty"`
}

// ToolCall represents a tool call on an assistant message.
type ToolCall struct {
	ID       string            `json:"id,omitempty"`
	Type     string            `json:"type"` // "function" or "custom"
	Function *FunctionCallBody `json:"function,omitempty"`
	Custom   *CustomCallBody   `json:"custom,omitempty"`
}

type FunctionCallBody struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type CustomCallBody struct {
	Name  string `json:"name,omitempty"`
	Input string `json:"input,omitempty"`
}

// ResponseFormat controls structured output in Chat Completions.
type ResponseFormat struct {
	Type       string      `json:"type"` // "text", "json_object", "json_schema"
	JSONSchema *JSONSchema `json:"json_schema,omitempty"`
}

type JSONSchema struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

// WebSearchOptions enables hosted web search in Chat Completions.
type WebSearchOptions struct {
	SearchContextSize string             `json:"search_context_size,omitempty"`
	UserLocation      *WebSearchLocation `json:"user_location,omitempty"`
}

type WebSearchLocation struct {
	Type        string                   `json:"type,omitempty"`
	Approximate *WebSearchApproxLocation `json:"approximate,omitempty"`
}

type WebSearchApproxLocation struct {
	Country  string `json:"country,omitempty"`
	Region   string `json:"region,omitempty"`
	City     string `json:"city,omitempty"`
	Timezone string `json:"timezone,omitempty"`
}

// Annotation carries URL citations on Chat Completions assistant messages.
type Annotation struct {
	Type        string       `json:"type"`
	URLCitation *URLCitation `json:"url_citation,omitempty"`
}

type URLCitation struct {
	URL        string `json:"url"`
	Title      string `json:"title,omitempty"`
	StartIndex int    `json:"start_index,omitempty"`
	EndIndex   int    `json:"end_index,omitempty"`
}
