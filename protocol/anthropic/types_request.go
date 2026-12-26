package anthropic

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/qwqzy/relayx/codec"
)

// Request represents a POST /v1/messages request body.
type Request struct {
	Model             string          `json:"model"`
	MaxTokens         int             `json:"max_tokens"`
	Messages          []Message       `json:"messages"`
	System            SystemPrompt    `json:"system,omitempty"`
	StopSequences     []string        `json:"stop_sequences,omitempty"`
	Stream            bool            `json:"stream,omitempty"`
	Temperature       *float64        `json:"temperature,omitempty"`
	TopP              *float64        `json:"top_p,omitempty"`
	TopK              *int            `json:"top_k,omitempty"`
	Tools             []Tool          `json:"tools,omitempty"`
	ToolChoice        *ToolChoice     `json:"tool_choice,omitempty"`
	Thinking          *ThinkingConfig `json:"thinking,omitempty"`
	OutputConfig      *OutputConfig   `json:"output_config,omitempty"`
	Metadata          *Metadata       `json:"metadata,omitempty"`
	ServiceTier       string          `json:"service_tier,omitempty"`
	CacheControl      *CacheControl   `json:"cache_control,omitempty"`
	Container         json.RawMessage `json:"container,omitempty"`
	ContextManagement json.RawMessage `json:"context_management,omitempty"`
}

// SystemPrompt handles Anthropic's system parameter (either a string or []ContentBlock).
type SystemPrompt struct {
	Text   *string
	Blocks []ContentBlock
}

func (s SystemPrompt) IsZero() bool {
	return s.Text == nil && len(s.Blocks) == 0
}

func (s SystemPrompt) MarshalJSON() ([]byte, error) {
	if len(s.Blocks) > 0 {
		return codec.Marshal(s.Blocks)
	}
	if s.Text != nil {
		return codec.Marshal(*s.Text)
	}
	return []byte("null"), nil
}

func (s *SystemPrompt) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		s.Text = nil
		s.Blocks = nil
		return nil
	}
	if trimmed[0] == '"' {
		var str string
		if err := codec.Unmarshal(trimmed, &str); err != nil {
			return err
		}
		s.Text = &str
		s.Blocks = nil
		return nil
	}
	if trimmed[0] == '[' {
		var blocks []ContentBlock
		if err := codec.Unmarshal(trimmed, &blocks); err != nil {
			return err
		}
		s.Blocks = blocks
		s.Text = nil
		return nil
	}
	return fmt.Errorf("anthropic: invalid system prompt JSON")
}

// MessageContent handles Anthropic's message.content and tool_result.content (string or []ContentBlock).
type MessageContent struct {
	Text   *string
	Blocks []ContentBlock
}

func StringContent(s string) MessageContent {
	return MessageContent{Text: &s}
}

func BlocksContent(blocks []ContentBlock) MessageContent {
	return MessageContent{Blocks: blocks}
}

func (c MessageContent) IsZero() bool {
	return c.Text == nil && len(c.Blocks) == 0
}

func (c MessageContent) MarshalJSON() ([]byte, error) {
	if len(c.Blocks) > 0 {
		return codec.Marshal(c.Blocks)
	}
	if c.Text != nil {
		return codec.Marshal(*c.Text)
	}
	return []byte("[]"), nil
}

func (c *MessageContent) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		c.Text = nil
		c.Blocks = nil
		return nil
	}
	if trimmed[0] == '"' {
		var str string
		if err := codec.Unmarshal(trimmed, &str); err != nil {
			return err
		}
		c.Text = &str
		c.Blocks = nil
		return nil
	}
	if trimmed[0] == '[' {
		var blocks []ContentBlock
		if err := codec.Unmarshal(trimmed, &blocks); err != nil {
			return err
		}
		c.Blocks = blocks
		c.Text = nil
		return nil
	}
	return fmt.Errorf("anthropic: invalid message content JSON")
}

// Message represents a single user/assistant turn in Messages API.
type Message struct {
	Role    string         `json:"role"`
	Content MessageContent `json:"content"`
}

// CacheControl represents Anthropic prompt caching breakpoints.
type CacheControl struct {
	Type string `json:"type"`          // "ephemeral"
	TTL  string `json:"ttl,omitempty"` // "5m", "1h"
}

// MediaSource represents Anthropic image/document source (base64, url, file, text, content).
type MediaSource struct {
	Type      string          `json:"type"` // "base64", "url", "file", "text", "content"
	MediaType string          `json:"media_type,omitempty"`
	Data      string          `json:"data,omitempty"`
	URL       string          `json:"url,omitempty"`
	FileID    string          `json:"file_id,omitempty"`
	Content   *MessageContent `json:"content,omitempty"`
}

// Citation models an Anthropic citation on a text content block.
type Citation struct {
	Type          string `json:"type,omitempty"`
	URL           string `json:"url,omitempty"`
	Title         string `json:"title,omitempty"`
	CitedText     string `json:"cited_text,omitempty"`
	StartIndex    *int   `json:"start_char_index,omitempty"`
	EndIndex      *int   `json:"end_char_index,omitempty"`
	DocumentIndex *int   `json:"document_index,omitempty"`
}

// ContentBlock models all Anthropic content block variants:
// text, thinking, redacted_thinking, image, document, search_result,
// tool_use, tool_result, server_tool_use, web_search_tool_result, etc.
type ContentBlock struct {
	Type string `json:"type"`

	// text
	Text      string     `json:"text,omitempty"`
	Citations []Citation `json:"citations,omitempty"`

	// thinking / redacted_thinking
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	Data      string `json:"data,omitempty"`

	// image / document / search_result
	Source    *MediaSource `json:"source,omitempty"`
	SourceURL string       `json:"-"` // search_result uses string "source"
	Title     string       `json:"title,omitempty"`
	Context   string       `json:"context,omitempty"`

	// tool_use / server_tool_use
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`

	// tool_result / web_search_tool_result
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   *MessageContent `json:"content,omitempty"`
	RawResult json.RawMessage `json:"-"`
	IsError   *bool           `json:"is_error,omitempty"`

	// prompt caching
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// MarshalJSON ensures RawResult is emitted for hosted *_tool_result blocks and SourceURL for search_result blocks.
func (b ContentBlock) MarshalJSON() ([]byte, error) {
	if len(b.RawResult) > 0 && b.Content == nil {
		type Alias ContentBlock
		return codec.Marshal(struct {
			Alias
			Content json.RawMessage `json:"content,omitempty"`
		}{
			Alias:   Alias(b),
			Content: b.RawResult,
		})
	}
	if b.SourceURL != "" && b.Source == nil {
		type Alias ContentBlock
		return codec.Marshal(struct {
			Alias
			Source string `json:"source,omitempty"`
		}{
			Alias:  Alias(b),
			Source: b.SourceURL,
		})
	}
	type Alias ContentBlock
	return codec.Marshal(Alias(b))
}

// UnmarshalJSON handles Anthropic's polymorphic "source" field (object on image/document, string on search_result)
// and arbitrary JSON content on hosted *_tool_result blocks (e.g., web_search_tool_result).
func (b *ContentBlock) UnmarshalJSON(data []byte) error {
	type Alias ContentBlock
	var aux struct {
		Alias
		Source  json.RawMessage `json:"source,omitempty"`
		Content json.RawMessage `json:"content,omitempty"`
	}
	if err := codec.Unmarshal(data, &aux); err != nil {
		return err
	}
	*b = ContentBlock(aux.Alias)
	if trimmed := bytes.TrimSpace(aux.Source); len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		if trimmed[0] == '"' {
			var s string
			if err := codec.Unmarshal(trimmed, &s); err != nil {
				return err
			}
			b.SourceURL = s
			b.Source = nil
		} else {
			var ms MediaSource
			if err := codec.Unmarshal(trimmed, &ms); err != nil {
				return err
			}
			b.Source = &ms
		}
	}
	if trimmed := bytes.TrimSpace(aux.Content); len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
		b.RawResult = append(json.RawMessage(nil), trimmed...)
		if b.Type == "tool_result" || b.Type == "search_result" {
			var mc MessageContent
			if err := codec.Unmarshal(trimmed, &mc); err == nil {
				b.Content = &mc
			}
		}
	}
	return nil
}

// ThinkingConfig controls Claude extended/adaptive thinking.
type ThinkingConfig struct {
	Type         string `json:"type"` // "enabled", "disabled", "adaptive"
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

// OutputConfig controls effort and structured JSON schema output.
type OutputConfig struct {
	Effort string        `json:"effort,omitempty"` // "low", "medium", "high", "max"
	Format *OutputFormat `json:"format,omitempty"`
}

type OutputFormat struct {
	Type   string          `json:"type"` // "json_schema"
	Schema json.RawMessage `json:"schema,omitempty"`
}

// ToolChoice controls Claude tool selection.
type ToolChoice struct {
	Type                   string `json:"type"` // "auto", "any", "tool", "none"
	Name                   string `json:"name,omitempty"`
	DisableParallelToolUse *bool  `json:"disable_parallel_tool_use,omitempty"`
}

// Tool models Anthropic custom function tools and hosted tools (e.g., web_search_20250305).
type Tool struct {
	Type         string          `json:"type,omitempty"` // empty or "custom" for function tools; e.g. "web_search_20250305" for hosted
	Name         string          `json:"name,omitempty"`
	Description  string          `json:"description,omitempty"`
	InputSchema  json.RawMessage `json:"input_schema,omitempty"`
	Strict       *bool           `json:"strict,omitempty"`
	CacheControl *CacheControl   `json:"cache_control,omitempty"`
	DeferLoading *bool           `json:"defer_loading,omitempty"`

	// Hosted web search fields
	MaxUses        *int               `json:"max_uses,omitempty"`
	AllowedDomains []string           `json:"allowed_domains,omitempty"`
	BlockedDomains []string           `json:"blocked_domains,omitempty"`
	UserLocation   *WebSearchLocation `json:"user_location,omitempty"`

	// Preserved raw JSON for other provider-specific hosted tools (bash, text_editor, etc.)
	Raw json.RawMessage `json:"-"`
}

type WebSearchLocation struct {
	Type     string `json:"type,omitempty"`
	City     string `json:"city,omitempty"`
	Region   string `json:"region,omitempty"`
	Country  string `json:"country,omitempty"`
	Timezone string `json:"timezone,omitempty"`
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
	if t.Type != "" && t.Type != "custom" && !isWebSearchType(t.Type) {
		t.Raw = append(json.RawMessage(nil), data...)
	}
	return nil
}

func isWebSearchType(t string) bool {
	return len(t) >= 10 && t[:10] == "web_search"
}

type Metadata struct {
	UserID string `json:"user_id,omitempty"`
}
