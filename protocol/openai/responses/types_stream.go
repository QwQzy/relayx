package responses

import "encoding/json"

// StreamEvent represents any OpenAI Responses API SSE event payload.
type StreamEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number,omitempty"`

	// Lifecycle events: response.created, response.in_progress, response.completed, response.incomplete, response.failed
	Response *Response `json:"response,omitempty"`

	// Item events: response.output_item.added, response.output_item.done
	OutputIndex int         `json:"output_index,omitempty"`
	Item        *OutputItem `json:"item,omitempty"`

	// Content part events: response.content_part.added, response.content_part.done
	ItemID       string       `json:"item_id,omitempty"`
	ContentIndex int          `json:"content_index,omitempty"`
	Part         *ContentItem `json:"part,omitempty"`

	// Reasoning summary part events
	SummaryIndex int          `json:"summary_index,omitempty"`
	SummaryPart  *SummaryText `json:"-"`

	// Delta events: output_text.delta, refusal.delta, function_call_arguments.delta,
	// custom_tool_call_input.delta, reasoning_summary_text.delta, reasoning_text.delta
	Delta     string `json:"delta,omitempty"`
	Text      string `json:"text,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Input     string `json:"input,omitempty"`
	Refusal   string `json:"refusal,omitempty"`
	Name      string `json:"name,omitempty"`

	// Annotation event: response.output_text.annotation.added
	AnnotationIndex int         `json:"annotation_index,omitempty"`
	Annotation      *Annotation `json:"annotation,omitempty"`

	// Error event
	Code    string          `json:"code,omitempty"`
	Message string          `json:"message,omitempty"`
	Param   string          `json:"param,omitempty"`
	Error   json.RawMessage `json:"error,omitempty"`
}
