package gemini

import "encoding/json"

// Response represents a non-streaming Gemini generateContent response body.
type Response struct {
	ResponseID     string          `json:"responseId,omitempty"`
	ModelVersion   string          `json:"modelVersion,omitempty"`
	Candidates     []Candidate     `json:"candidates,omitempty"`
	PromptFeedback *PromptFeedback `json:"promptFeedback,omitempty"`
	UsageMetadata  *UsageMetadata  `json:"usageMetadata,omitempty"`
	Error          json.RawMessage `json:"error,omitempty"`
}

type Candidate struct {
	Index             int                `json:"index,omitempty"`
	Content           *Content           `json:"content,omitempty"`
	FinishReason      string             `json:"finishReason,omitempty"`
	GroundingMetadata *GroundingMetadata `json:"groundingMetadata,omitempty"`
	LogprobsResult    json.RawMessage    `json:"logprobsResult,omitempty"`
}

type PromptFeedback struct {
	BlockReason string `json:"blockReason,omitempty"`
}

// GroundingMetadata carries Google Search grounding queries and source chunks.
type GroundingMetadata struct {
	WebSearchQueries []string         `json:"webSearchQueries,omitempty"`
	GroundingChunks  []GroundingChunk `json:"groundingChunks,omitempty"`
}

type GroundingChunk struct {
	Web *GroundingWeb `json:"web,omitempty"`
}

type GroundingWeb struct {
	URI   string `json:"uri,omitempty"`
	Title string `json:"title,omitempty"`
}

// UsageMetadata represents Gemini token accounting.
type UsageMetadata struct {
	PromptTokenCount        int                 `json:"promptTokenCount,omitempty"`
	CandidatesTokenCount    int                 `json:"candidatesTokenCount,omitempty"`
	TotalTokenCount         int                 `json:"totalTokenCount,omitempty"`
	CachedContentTokenCount int                 `json:"cachedContentTokenCount,omitempty"`
	ThoughtsTokenCount      int                 `json:"thoughtsTokenCount,omitempty"`
	PromptTokensDetails     []ModalityTokenItem `json:"promptTokensDetails,omitempty"`
	CandidatesTokensDetails []ModalityTokenItem `json:"candidatesTokensDetails,omitempty"`
}

type ModalityTokenItem struct {
	Modality   string `json:"modality"`
	TokenCount int    `json:"tokenCount"`
}
