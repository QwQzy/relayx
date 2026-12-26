package responses

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/qwqzy/relayx/codec"
)

// Request represents a POST /v1/responses request body.
type Request struct {
	Model                string            `json:"model,omitempty"`
	Input                Input             `json:"input,omitempty"`
	Instructions         string            `json:"instructions,omitempty"`
	MaxOutputTokens      *int              `json:"max_output_tokens,omitempty"`
	Temperature          *float64          `json:"temperature,omitempty"`
	TopP                 *float64          `json:"top_p,omitempty"`
	TopLogprobs          *int              `json:"top_logprobs,omitempty"`
	Stream               bool              `json:"stream,omitempty"`
	Store                *bool             `json:"store,omitempty"`
	Background           *bool             `json:"background,omitempty"`
	PreviousResponseID   string            `json:"previous_response_id,omitempty"`
	Truncation           string            `json:"truncation,omitempty"`
	Include              []string          `json:"include,omitempty"`
	Metadata             map[string]string `json:"metadata,omitempty"`
	User                 string            `json:"user,omitempty"`
	SafetyIdentifier     string            `json:"safety_identifier,omitempty"`
	ServiceTier          string            `json:"service_tier,omitempty"`
	PromptCacheKey       string            `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention string            `json:"prompt_cache_retention,omitempty"`
	MaxToolCalls         *int              `json:"max_tool_calls,omitempty"`
	ParallelToolCalls    *bool             `json:"parallel_tool_calls,omitempty"`
	Reasoning            *ReasoningConfig  `json:"reasoning,omitempty"`
	Text                 *TextConfig       `json:"text,omitempty"`
	Tools                []Tool            `json:"tools,omitempty"`
	ToolChoice           json.RawMessage   `json:"tool_choice,omitempty"`
}

// Input handles the Responses input union: either a plain string or []InputItem.
type Input struct {
	Text  *string
	Items []InputItem
}

func (in Input) MarshalJSON() ([]byte, error) {
	if len(in.Items) > 0 {
		return codec.Marshal(in.Items)
	}
	if in.Text != nil {
		return codec.Marshal(*in.Text)
	}
	return []byte("[]"), nil
}

func (in *Input) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		in.Text = nil
		in.Items = nil
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := codec.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		in.Text = &s
		in.Items = nil
		return nil
	}
	if trimmed[0] == '[' {
		var items []InputItem
		if err := codec.Unmarshal(trimmed, &items); err != nil {
			return err
		}
		in.Items = items
		in.Text = nil
		return nil
	}
	return fmt.Errorf("responses: invalid input JSON")
}

// InputItem models any Responses API input item (message, function_call, function_call_output,
// custom_tool_call, custom_tool_call_output, reasoning, etc.).
type InputItem struct {
	Type   string `json:"type,omitempty"`
	ID     string `json:"id,omitempty"`
	Role   string `json:"role,omitempty"`
	Status string `json:"status,omitempty"`

	// Message content (string or []ContentItem)
	Content ItemContent `json:"content,omitempty"`

	// function_call / custom_tool_call
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Input     string `json:"input,omitempty"` // custom_tool_call input

	// function_call_output / custom_tool_call_output
	Output ItemContent `json:"output,omitempty"`

	// reasoning item
	Summary          []SummaryText `json:"summary,omitempty"`
	EncryptedContent string        `json:"encrypted_content,omitempty"`
}

// ItemContent handles content/output fields that can be either string or []ContentItem.
type ItemContent struct {
	Text  *string
	Parts []ContentItem
}

func StringItemContent(s string) ItemContent {
	return ItemContent{Text: &s}
}

func PartsItemContent(parts []ContentItem) ItemContent {
	return ItemContent{Parts: parts}
}

func (c ItemContent) IsZero() bool {
	return c.Text == nil && len(c.Parts) == 0
}

func (c ItemContent) MarshalJSON() ([]byte, error) {
	if len(c.Parts) > 0 {
		return codec.Marshal(c.Parts)
	}
	if c.Text != nil {
		return codec.Marshal(*c.Text)
	}
	return []byte("null"), nil
}

func (c *ItemContent) UnmarshalJSON(data []byte) error {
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
		var parts []ContentItem
		if err := codec.Unmarshal(trimmed, &parts); err != nil {
			return err
		}
		c.Parts = parts
		c.Text = nil
		return nil
	}
	// Fallback: stringify unexpected object payloads without failing.
	s := string(trimmed)
	c.Text = &s
	return nil
}

// ContentItem represents an element inside message content (input_text, output_text, input_image, input_file, input_audio, refusal, etc.).
type ContentItem struct {
	Type        string       `json:"type"`
	Text        string       `json:"text,omitempty"`
	Refusal     string       `json:"refusal,omitempty"`
	ImageURL    string       `json:"image_url,omitempty"`
	AudioURL    string       `json:"audio_url,omitempty"`
	AudioFormat *AudioFormat `json:"format,omitempty"`
	FileID      string       `json:"file_id,omitempty"`
	FileData    string       `json:"file_data,omitempty"`
	FileURL     string       `json:"file_url,omitempty"`
	Filename    string       `json:"filename,omitempty"`
	Detail      string       `json:"detail,omitempty"`
	Annotations []Annotation `json:"annotations,omitempty"`
}

// AudioFormat describes encoding metadata on a Responses input_audio part.
type AudioFormat struct {
	Type       string `json:"type,omitempty"`
	SampleRate *int   `json:"sample_rate,omitempty"`
}

// SummaryText represents a reasoning summary element.
type SummaryText struct {
	Type string `json:"type"` // "summary_text"
	Text string `json:"text"`
}

// ReasoningConfig configures reasoning behavior on Responses requests/responses.
type ReasoningConfig struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

// TextConfig configures text output formatting and verbosity.
type TextConfig struct {
	Format    *TextFormat `json:"format,omitempty"`
	Verbosity string      `json:"verbosity,omitempty"`
}

// TextFormat configures text/json_object/json_schema structured output.
type TextFormat struct {
	Type        string          `json:"type"` // "text", "json_object", "json_schema"
	Name        string          `json:"name,omitempty"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`
}

// Tool models Responses API tool definitions (function, custom, web_search, code_interpreter, file_search, mcp, namespace).
type Tool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name,omitempty"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      *bool           `json:"strict,omitempty"`

	// Custom tool format
	Format json.RawMessage `json:"format,omitempty"`

	// Namespace container
	Tools []Tool `json:"tools,omitempty"`

	// Web search fields
	SearchContextSize string             `json:"search_context_size,omitempty"`
	UserLocation      *WebSearchLocation `json:"user_location,omitempty"`
	Filters           *WebSearchFilters  `json:"filters,omitempty"`
	ExternalWebAccess *bool              `json:"external_web_access,omitempty"`

	// Preserved raw JSON for other hosted tools (file_search, code_interpreter, mcp, etc.)
	Raw json.RawMessage `json:"-"`
}

type WebSearchLocation struct {
	Type     string `json:"type,omitempty"`
	Country  string `json:"country,omitempty"`
	Region   string `json:"region,omitempty"`
	City     string `json:"city,omitempty"`
	Timezone string `json:"timezone,omitempty"`
}

type WebSearchFilters struct {
	AllowedDomains []string `json:"allowed_domains,omitempty"`
}

func (t Tool) MarshalJSON() ([]byte, error) {
	if len(t.Raw) > 0 {
		return t.Raw, nil
	}
	type Alias Tool
	return codec.Marshal(Alias(t))
}

func (t *Tool) UnmarshalJSON(data []byte) error {
	type Alias Tool
	var aux Alias
	if err := codec.Unmarshal(data, &aux); err != nil {
		return err
	}
	*t = Tool(aux)
	switch t.Type {
	case "function", "custom", "namespace", "web_search", "web_search_preview", "web_search_preview_2025_03_11":
	default:
		t.Raw = append(json.RawMessage(nil), data...)
	}
	return nil
}

// Annotation represents an output_text annotation (e.g., url_citation).
type Annotation struct {
	Type       string `json:"type"`
	URL        string `json:"url,omitempty"`
	Title      string `json:"title,omitempty"`
	StartIndex int    `json:"start_index,omitempty"`
	EndIndex   int    `json:"end_index,omitempty"`
}
