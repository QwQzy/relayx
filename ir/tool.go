package ir

import "encoding/json"

// ToolKind categorizes tool definitions across all four protocols.
type ToolKind string

const (
	ToolKindFunction      ToolKind = "function"
	ToolKindCustom        ToolKind = "custom"         // OpenAI Responses custom/grammar tool
	ToolKindWebSearch     ToolKind = "web_search"     // Hosted web search across all 4 protocols
	ToolKindCodeExecution ToolKind = "code_execution" // Hosted code interpreter / execution
	ToolKindFileSearch    ToolKind = "file_search"    // OpenAI file_search
	ToolKindMCP           ToolKind = "mcp"            // Hosted MCP server tool
	ToolKindURLContext    ToolKind = "url_context"    // Gemini urlContext / Anthropic web_fetch
	ToolKindProviderRaw   ToolKind = "provider_raw"   // Unknown provider-specific hosted tool preserved verbatim
)

// Tool represents a unified tool definition.
type Tool struct {
	Kind ToolKind `json:"kind"`

	// Function / Custom tool fields
	Name        string          `json:"name,omitempty"`
	Namespace   string          `json:"namespace,omitempty"` // OpenAI Responses namespaced tool
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"` // JSON Schema object
	Strict      *bool           `json:"strict,omitempty"`

	// Custom tool format (OpenAI Responses custom tool)
	CustomFormat json.RawMessage `json:"custom_format,omitempty"`

	// Hosted WebSearch configuration
	WebSearch *WebSearchConfig `json:"web_search,omitempty"`

	// Anthropic prompt caching & deferral
	CacheControl *CacheControl `json:"cache_control,omitempty"`
	DeferLoading *bool         `json:"defer_loading,omitempty"`

	// Raw provider-specific tool payload for lossless round-tripping
	ProviderType string          `json:"provider_type,omitempty"`
	Raw          json.RawMessage `json:"raw,omitempty"`
}

// WebSearchConfig captures hosted web search options across OpenAI, Anthropic, and Gemini.
type WebSearchConfig struct {
	SearchContextSize string             `json:"search_context_size,omitempty"` // low / medium / high
	MaxUses           *int               `json:"max_uses,omitempty"`
	AllowedDomains    []string           `json:"allowed_domains,omitempty"`
	BlockedDomains    []string           `json:"blocked_domains,omitempty"`
	UserLocation      *WebSearchLocation `json:"user_location,omitempty"`
	ToolVersion       string             `json:"tool_version,omitempty"` // e.g., web_search_20250305, web_search_preview
	ExternalWebAccess *bool              `json:"external_web_access,omitempty"`
	DynamicThreshold  *float64           `json:"dynamic_threshold,omitempty"` // Gemini dynamicRetrievalConfig
}

// WebSearchLocation models approximate user location for grounded web search.
type WebSearchLocation struct {
	Type      string   `json:"type,omitempty"` // approximate
	Country   string   `json:"country,omitempty"`
	Region    string   `json:"region,omitempty"`
	City      string   `json:"city,omitempty"`
	Timezone  string   `json:"timezone,omitempty"`
	Latitude  *float64 `json:"latitude,omitempty"`
	Longitude *float64 `json:"longitude,omitempty"`
}

// ToolChoiceMode represents how the model should select tools.
type ToolChoiceMode string

const (
	ToolChoiceAuto     ToolChoiceMode = "auto"
	ToolChoiceNone     ToolChoiceMode = "none"
	ToolChoiceRequired ToolChoiceMode = "required" // Anthropic "any", Gemini "ANY"
	ToolChoiceTool     ToolChoiceMode = "tool"     // Specific named tool
)

// ToolChoice unifies tool selection controls across all four protocols.
type ToolChoice struct {
	Mode                   ToolChoiceMode `json:"mode,omitempty"`
	ToolName               string         `json:"tool_name,omitempty"`
	ToolType               string         `json:"tool_type,omitempty"` // function, custom, or hosted tool type
	AllowedToolNames       []string       `json:"allowed_tool_names,omitempty"`
	DisableParallelToolUse *bool          `json:"disable_parallel_tool_use,omitempty"`
}

// ToolCall represents a model-emitted tool invocation.
type ToolCall struct {
	ID               string `json:"id,omitempty"`
	CallID           string `json:"call_id,omitempty"` // OpenAI Responses call_id (distinct from item id)
	Name             string `json:"name"`
	Namespace        string `json:"namespace,omitempty"`
	Arguments        string `json:"arguments,omitempty"` // JSON string (or raw text for custom tools)
	IsCustom         bool   `json:"is_custom,omitempty"`
	ThoughtSignature string `json:"thought_signature,omitempty"` // Gemini 2.5/3 thoughtSignature on functionCall
}

// ToolResult represents a tool execution result fed back to the model.
type ToolResult struct {
	ToolCallID string        `json:"tool_call_id,omitempty"`
	Name       string        `json:"name,omitempty"` // Required by Gemini functionResponse
	Content    []ContentPart `json:"content,omitempty"`
	IsError    bool          `json:"is_error,omitempty"`
	IsCustom   bool          `json:"is_custom,omitempty"`
}

// NamespacedTool records the original namespace and unprefixed name of a flattened tool.
type NamespacedTool struct {
	Namespace string `json:"namespace"`
	Name      string `json:"name"`
}

// ToolSessionState carries request-time tool mappings into response/stream conversion
// so lossless round-trip restoration works across protocols (e.g., OpenAI Responses
// custom tools or namespaced tools sent through Chat/Anthropic/Gemini).
type ToolSessionState struct {
	CustomTools map[string]struct{}       `json:"custom_tools,omitempty"`
	Namespaces  map[string]NamespacedTool `json:"namespaces,omitempty"` // flattenedName -> original (namespace, name)
	CallIDNames map[string]string         `json:"call_id_names,omitempty"`
}

// RegisterCustomTool marks a tool name as a Responses custom tool.
func (s *ToolSessionState) RegisterCustomTool(name string) {
	if s == nil || name == "" {
		return
	}
	if s.CustomTools == nil {
		s.CustomTools = make(map[string]struct{})
	}
	s.CustomTools[name] = struct{}{}
}

// IsCustomTool reports whether name was originally declared as a custom tool.
func (s *ToolSessionState) IsCustomTool(name string) bool {
	if s == nil || len(s.CustomTools) == 0 {
		return false
	}
	_, ok := s.CustomTools[name]
	return ok
}

// FlattenToolName produces a wire-safe flattened name ("namespace__name") for protocols
// without native tool namespaces, and records the mapping so responses can restore it.
func (s *ToolSessionState) FlattenToolName(namespace, name string) string {
	if namespace == "" {
		return name
	}
	flattened := namespace + "__" + name
	if s != nil {
		if s.Namespaces == nil {
			s.Namespaces = make(map[string]NamespacedTool)
		}
		s.Namespaces[flattened] = NamespacedTool{
			Namespace: namespace,
			Name:      name,
		}
		if s.IsCustomTool(name) {
			s.RegisterCustomTool(flattened)
		}
	}
	return flattened
}

// ResolveToolName restores (namespace, name) for a flattened tool name if recorded in session state.
func (s *ToolSessionState) ResolveToolName(existingNS, name string) (namespace, resolvedName string) {
	if existingNS != "" {
		return existingNS, name
	}
	if s == nil || len(s.Namespaces) == 0 {
		return "", name
	}
	if orig, ok := s.Namespaces[name]; ok {
		return orig.Namespace, orig.Name
	}
	return "", name
}
