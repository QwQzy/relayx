package ir

import "encoding/json"

// ReasoningMode controls whether extended thinking / reasoning is active.
type ReasoningMode string

const (
	ReasoningModeUnspecified ReasoningMode = ""
	ReasoningModeEnabled     ReasoningMode = "enabled"
	ReasoningModeDisabled    ReasoningMode = "disabled"
	ReasoningModeAdaptive    ReasoningMode = "adaptive" // Anthropic adaptive thinking
)

// ReasoningConfig is the superset reasoning control across all four protocols.
type ReasoningConfig struct {
	Mode            ReasoningMode `json:"mode,omitempty"`
	Effort          string        `json:"effort,omitempty"`           // none, minimal, low, medium, high, max, xhigh
	BudgetTokens    *int          `json:"budget_tokens,omitempty"`    // Exact thinking token budget (Claude/Gemini)
	IncludeThoughts *bool         `json:"include_thoughts,omitempty"` // Gemini includeThoughts
	Summary         string        `json:"summary,omitempty"`          // OpenAI Responses reasoning.summary (auto/concise/detailed)
}

// OutputFormatType specifies structured output mode.
type OutputFormatType string

const (
	OutputFormatText       OutputFormatType = "text"
	OutputFormatJSONObject OutputFormatType = "json_object"
	OutputFormatJSONSchema OutputFormatType = "json_schema"
)

// OutputFormat unifies response_format (Chat), text.format (Responses),
// output_config.format (Anthropic), and responseMimeType/responseJsonSchema (Gemini).
type OutputFormat struct {
	Type        OutputFormatType `json:"type,omitempty"`
	Name        string           `json:"name,omitempty"`
	Description string           `json:"description,omitempty"`
	Schema      json.RawMessage  `json:"schema,omitempty"`
	Strict      *bool            `json:"strict,omitempty"`
	MIMEType    string           `json:"mime_type,omitempty"`
}

// SafetySetting represents Gemini content safety thresholds.
type SafetySetting struct {
	Category  string `json:"category"`
	Threshold string `json:"threshold"`
}

// RequestExtensions holds strongly-typed provider-specific request fields that do not
// have direct equivalents in every protocol, allowing lossless round-trips and explicit
// diagnostic reporting when targeting another protocol.
type RequestExtensions struct {
	// OpenAI Chat & Responses
	Store                 *bool           `json:"store,omitempty"`
	ServiceTier           string          `json:"service_tier,omitempty"`
	PromptCacheKey        string          `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention  string          `json:"prompt_cache_retention,omitempty"`
	SafetyIdentifier      string          `json:"safety_identifier,omitempty"`
	PreviousResponseID    string          `json:"previous_response_id,omitempty"`
	Truncation            string          `json:"truncation,omitempty"`
	Include               []string        `json:"include,omitempty"`
	Background            *bool           `json:"background,omitempty"`
	MaxToolCalls          *int            `json:"max_tool_calls,omitempty"`
	Verbosity             string          `json:"verbosity,omitempty"`
	LogitBias             json.RawMessage `json:"logit_bias,omitempty"`
	Prediction            json.RawMessage `json:"prediction,omitempty"`
	AudioConfig           json.RawMessage `json:"audio_config,omitempty"`
	Modalities            []string        `json:"modalities,omitempty"`

	// Anthropic
	UserID       string        `json:"user_id,omitempty"`
	Container    json.RawMessage `json:"container,omitempty"`
	ContextMgmt  json.RawMessage `json:"context_management,omitempty"`
	TopCacheCtrl *CacheControl `json:"top_cache_control,omitempty"`

	// Gemini
	SafetySettings    []SafetySetting `json:"safety_settings,omitempty"`
	CachedContent     string          `json:"cached_content,omitempty"`
	MediaResolution   string          `json:"media_resolution,omitempty"`
	ResponseModalities []string       `json:"response_modalities,omitempty"`
	ImageConfig       json.RawMessage `json:"image_config,omitempty"`
}

// Request is the canonical superset representation of a chat/generation request.
type Request struct {
	SourceProtocol Protocol `json:"source_protocol,omitempty"`

	Model string `json:"model,omitempty"`

	// System instructions kept as structured blocks so prompt cache checkpoints survive intact.
	System []ContentPart `json:"system,omitempty"`

	// Conversation messages.
	Messages []Message `json:"messages,omitempty"`

	// Tools & invocation policy.
	Tools             []Tool      `json:"tools,omitempty"`
	ToolChoice        *ToolChoice `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool       `json:"parallel_tool_calls,omitempty"`

	// Core sampling & generation controls.
	MaxTokens        *int     `json:"max_tokens,omitempty"`
	Temperature      *float64 `json:"temperature,omitempty"`
	TopP             *float64 `json:"top_p,omitempty"`
	TopK             *int     `json:"top_k,omitempty"`
	StopSequences    []string `json:"stop_sequences,omitempty"`
	CandidateCount   *int     `json:"candidate_count,omitempty"`
	Seed             *int64   `json:"seed,omitempty"`
	PresencePenalty  *float64 `json:"presence_penalty,omitempty"`
	FrequencyPenalty *float64 `json:"frequency_penalty,omitempty"`
	Logprobs         *bool    `json:"logprobs,omitempty"`
	TopLogprobs      *int     `json:"top_logprobs,omitempty"`

	// Reasoning & structured outputs.
	Reasoning    *ReasoningConfig `json:"reasoning,omitempty"`
	OutputFormat *OutputFormat    `json:"output_format,omitempty"`

	// Streaming controls.
	Stream             bool  `json:"stream,omitempty"`
	StreamIncludeUsage *bool `json:"stream_include_usage,omitempty"`

	// Metadata (user / key-value pairs).
	User     string            `json:"user,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`

	// Provider-specific extensions preserved for lossless passthrough/diagnostics.
	Extensions RequestExtensions `json:"extensions,omitempty"`
}
