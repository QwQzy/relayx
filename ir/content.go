package ir

import "encoding/json"

// Role represents a conversation turn role in canonical form.
type Role string

const (
	RoleSystem    Role = "system"
	RoleDeveloper Role = "developer"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ContentType identifies the semantic kind of a ContentPart.
type ContentType string

const (
	ContentTypeText             ContentType = "text"
	ContentTypeThinking         ContentType = "thinking"
	ContentTypeRedactedThinking ContentType = "redacted_thinking"
	ContentTypeRefusal          ContentType = "refusal"
	ContentTypeImage            ContentType = "image"
	ContentTypeAudio            ContentType = "audio"
	ContentTypeVideo            ContentType = "video"
	ContentTypeFile             ContentType = "file"
	ContentTypeToolCall         ContentType = "tool_call"
	ContentTypeToolResult       ContentType = "tool_result"
	ContentTypeServerToolUse    ContentType = "server_tool_use"
	ContentTypeServerToolResult ContentType = "server_tool_result"
	ContentTypeCodeExecution    ContentType = "code_execution"
	ContentTypeCodeResult       ContentType = "code_execution_result"
)

// CacheControl represents prompt caching hints (Anthropic cache_control with 5m/1h TTL).
type CacheControl struct {
	Type string `json:"type"`          // e.g. "ephemeral"
	TTL  string `json:"ttl,omitempty"` // e.g. "5m", "1h"
}

// Citation represents a grounded source reference attached to a text segment.
type Citation struct {
	Type          string          `json:"type,omitempty"` // url_citation, char_location, page_location, web_search_result_location, etc.
	URL           string          `json:"url,omitempty"`
	Title         string          `json:"title,omitempty"`
	CitedText     string          `json:"cited_text,omitempty"`
	StartIndex    *int            `json:"start_index,omitempty"`
	EndIndex      *int            `json:"end_index,omitempty"`
	DocumentIndex *int            `json:"document_index,omitempty"`
	Raw           json.RawMessage `json:"raw,omitempty"`
}

// ThinkingBlock carries reasoning text, opaque signature, summary, or redacted payload.
type ThinkingBlock struct {
	Text             string   `json:"text,omitempty"`
	Summary          []string `json:"summary,omitempty"`           // OpenAI Responses reasoning summary parts
	Signature        string   `json:"signature,omitempty"`         // Anthropic thinking signature / Gemini thoughtSignature
	EncryptedContent string   `json:"encrypted_content,omitempty"` // OpenAI Responses encrypted_content / Anthropic redacted_thinking.data
	ID               string   `json:"id,omitempty"`                // OpenAI Responses reasoning item id
}

// ServerToolUse models a provider-executed tool invocation (e.g., web_search_call, server_tool_use).
type ServerToolUse struct {
	ID     string          `json:"id,omitempty"`
	Name   string          `json:"name,omitempty"`
	Type   string          `json:"type,omitempty"`
	Status string          `json:"status,omitempty"`
	Input  json.RawMessage `json:"input,omitempty"`
	Raw    json.RawMessage `json:"raw,omitempty"`
}

// ServerToolResult models the output of a provider-executed tool (e.g., web_search_tool_result).
type ServerToolResult struct {
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Type      string          `json:"type,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
	Raw       json.RawMessage `json:"raw,omitempty"`
}

// CodeExecution models Gemini executableCode or OpenAI code_interpreter calls.
type CodeExecution struct {
	Language string `json:"language,omitempty"`
	Code     string `json:"code,omitempty"`
}

// CodeExecutionResult models Gemini codeExecutionResult or code_interpreter outputs.
type CodeExecutionResult struct {
	Outcome string `json:"outcome,omitempty"`
	Output  string `json:"output,omitempty"`
}

// ContentPart is a strongly-typed union representing a single block within a message.
type ContentPart struct {
	Type ContentType `json:"type"`

	// Text / Refusal
	Text             string     `json:"text,omitempty"`
	Citations        []Citation `json:"citations,omitempty"`
	ThoughtSignature string     `json:"thought_signature,omitempty"` // Gemini signature attached to a text/function part

	// Thinking / RedactedThinking
	Thinking *ThinkingBlock `json:"thinking,omitempty"`

	// Multimodal (Image / Audio / Video / File)
	Media *MediaSource `json:"media,omitempty"`

	// Function / Custom tool calls & results
	ToolCall   *ToolCall   `json:"tool_call,omitempty"`
	ToolResult *ToolResult `json:"tool_result,omitempty"`

	// Hosted server tools & code execution
	ServerToolUse       *ServerToolUse       `json:"server_tool_use,omitempty"`
	ServerToolResult    *ServerToolResult    `json:"server_tool_result,omitempty"`
	CodeExecution       *CodeExecution       `json:"code_execution,omitempty"`
	CodeExecutionResult *CodeExecutionResult `json:"code_execution_result,omitempty"`

	// Prompt cache checkpoint (Anthropic)
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// TextPart constructs a text ContentPart.
func TextPart(text string) ContentPart {
	return ContentPart{Type: ContentTypeText, Text: text}
}

// Message represents a single turn in a conversation.
type Message struct {
	Role    Role          `json:"role"`
	Name    string        `json:"name,omitempty"`
	Content []ContentPart `json:"content"`
}

// TextContent concatenates all plain text parts in the message.
func (m Message) TextContent() string {
	var n int
	for i := range m.Content {
		if m.Content[i].Type == ContentTypeText {
			n += len(m.Content[i].Text)
		}
	}
	if n == 0 {
		return ""
	}
	buf := make([]byte, 0, n)
	for i := range m.Content {
		if m.Content[i].Type == ContentTypeText {
			buf = append(buf, m.Content[i].Text...)
		}
	}
	return string(buf)
}
