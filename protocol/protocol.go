package protocol

import (
	"context"

	"github.com/qwqzy/relayx/ir"
)

// Options carries per-request or per-stream protocol conversion settings passed
// down to protocol adapters.
type Options struct {
	// Model overrides the output request/response model name when non-empty.
	Model string

	// LossPolicy governs whether request conversion fails on diagnostics.
	LossPolicy ir.LossPolicy

	// MediaResolver fetches remote media URLs when the target protocol requires inline base64.
	MediaResolver ir.MediaResolver

	// ToolState preserves request-time tool mappings (custom tools, namespaces, call ID -> name)
	// so responses and streams can restore exact protocol shapes.
	ToolState *ir.ToolSessionState

	// Anthropic-specific options.
	AnthropicDefaultMaxTokens func(model string) int
	AnthropicWebSearchVersion string // Default: "web_search_20250305"

	// Gemini-specific options.
	GeminiDefaultSafetySettings []ir.SafetySetting

	// Stream-specific options.
	StreamID               string
	StreamModel            string
	StreamCreatedAt        int64
	StreamIncludeUsage     bool
	EmitSequenceNumber     bool // OpenAI Responses SSE sequence_number contract
}

// ConvertContext wraps a Go context, options, and diagnostic collector for one conversion call.
type ConvertContext struct {
	Ctx         context.Context
	Options     *Options
	Diagnostics *ir.DiagnosticCollector
}

// NewConvertContext creates a ConvertContext with non-nil defaults.
func NewConvertContext(ctx context.Context, opts *Options) *ConvertContext {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts == nil {
		opts = &Options{}
	}
	return &ConvertContext{
		Ctx:         ctx,
		Options:     opts,
		Diagnostics: &ir.DiagnosticCollector{},
	}
}

// AddDiagnostic records a diagnostic on the conversion context.
func (c *ConvertContext) AddDiagnostic(severity ir.Severity, code, path, format string, args ...any) {
	if c == nil || c.Diagnostics == nil {
		return
	}
	c.Diagnostics.Addf(severity, code, path, format, args...)
}

// RequestCodec handles request conversion between a wire protocol and canonical IR.
type RequestCodec interface {
	// DecodeRequestBytes unmarshals raw wire JSON directly into canonical IR.
	DecodeRequestBytes(c *ConvertContext, data []byte) (*ir.Request, error)
	// DecodeRequest converts a protocol-native typed DTO into canonical IR.
	DecodeRequest(c *ConvertContext, req any) (*ir.Request, error)
	// EncodeRequest encodes canonical IR into a protocol-native typed DTO.
	EncodeRequest(c *ConvertContext, req *ir.Request) (any, error)
	// EncodeRequestBytes encodes canonical IR directly into wire JSON bytes.
	EncodeRequestBytes(c *ConvertContext, req *ir.Request) ([]byte, error)
}

// ResponseCodec handles non-streaming response conversion between a wire protocol and canonical IR.
type ResponseCodec interface {
	DecodeResponseBytes(c *ConvertContext, data []byte) (*ir.Response, error)
	DecodeResponse(c *ConvertContext, resp any) (*ir.Response, error)
	EncodeResponse(c *ConvertContext, resp *ir.Response) (any, error)
	EncodeResponseBytes(c *ConvertContext, resp *ir.Response) ([]byte, error)
}

// StreamDecoder maintains per-stream state to decode upstream wire chunks into canonical ir.StreamEvents.
type StreamDecoder interface {
	// DecodeChunk processes a single upstream typed DTO chunk.
	DecodeChunk(c *ConvertContext, chunk any) ([]ir.StreamEvent, error)
	// DecodeChunkBytes processes a single upstream SSE data payload (JSON bytes).
	DecodeChunkBytes(c *ConvertContext, data []byte) ([]ir.StreamEvent, error)
	// Finalize flushes any buffered terminal events when the upstream stream ends.
	Finalize(c *ConvertContext) ([]ir.StreamEvent, error)
	// Release returns the decoder and its reusable buffers to its internal sync.Pool.
	// The decoder must not be used after Release is called.
	Release()
}

// StreamEncoder maintains per-stream state to encode canonical ir.StreamEvents into downstream wire chunks.
type StreamEncoder interface {
	// EncodeEvent encodes a canonical stream event into zero or more downstream typed DTO chunks.
	EncodeEvent(c *ConvertContext, event ir.StreamEvent) ([]any, error)
	// EncodeEventBytes encodes a canonical stream event into zero or more downstream SSE frames (event name + JSON payload).
	EncodeEventBytes(c *ConvertContext, event ir.StreamEvent) ([]StreamFrame, error)
	// Finalize flushes any required closing frames (e.g., message_stop, response.completed, usage chunk).
	Finalize(c *ConvertContext) ([]any, error)
	// FinalizeBytes is the byte-oriented counterpart to Finalize.
	FinalizeBytes(c *ConvertContext) ([]StreamFrame, error)
	// Release returns the encoder and its reusable buffers to its internal sync.Pool.
	// The encoder must not be used after Release is called.
	Release()
}

// StreamFrame represents a single serialized SSE frame ready to write to a downstream client.
type StreamFrame struct {
	// Event is the optional SSE "event:" line (used by Anthropic and OpenAI Responses; empty for Chat/Gemini).
	Event string
	// Data is the serialized JSON payload for the SSE "data:" line.
	Data []byte
}

// StreamCodec creates stateful stream decoders and encoders for a protocol.
type StreamCodec interface {
	NewStreamDecoder(opts *Options) StreamDecoder
	NewStreamEncoder(opts *Options) StreamEncoder
}

// Adapter is the complete implementation of a single wire protocol.
type Adapter interface {
	Protocol() ir.Protocol
	RequestCodec
	ResponseCodec
	StreamCodec
}
