package relayx

import (
	"context"
	"sync"

	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

// StreamConverter maintains per-stream state to translate a sequence of upstream
// streaming chunks into downstream chunks (both typed DTO and serialized SSE frames).
//
// Call Close when the stream finishes to return the converter and its internal
// decoder/encoder state machines back to the sync.Pool for reuse.
type StreamConverter struct {
	from        ir.Protocol
	to          ir.Protocol
	decoder     protocol.StreamDecoder
	encoder     protocol.StreamEncoder
	opts        Options
	cc          protocol.ConvertContext
	diagnostics ir.DiagnosticCollector
	usage       ir.Usage
	hasUsage    bool
	finalized   bool
	closed      bool
	frameBuf    []StreamFrame
	anyBuf      []any
}

var streamConverterPool = sync.Pool{
	New: func() any {
		return &StreamConverter{
			frameBuf: make([]StreamFrame, 0, 4),
			anyBuf:   make([]any, 0, 4),
		}
	},
}

// NewStreamConverter creates (or borrows from pool) a stateful streaming converter from `from` to `to`.
// Callers should defer conv.Close() once the stream completes to enable full object pooling.
func NewStreamConverter(from, to ir.Protocol, opts *Options) (*StreamConverter, error) {
	src, err := resolveAdapter(from)
	if err != nil {
		return nil, err
	}
	dst, err := resolveAdapter(to)
	if err != nil {
		return nil, err
	}

	sc := streamConverterPool.Get().(*StreamConverter)
	sc.from = from
	sc.to = to
	if opts != nil {
		sc.opts = *opts
	} else {
		sc.opts = Options{}
	}
	sc.diagnostics.Reset()
	sc.usage = ir.Usage{}
	sc.hasUsage = false
	sc.finalized = false
	sc.closed = false
	sc.cc.Ctx = nil
	sc.cc.Options = &sc.opts
	sc.cc.Diagnostics = &sc.diagnostics
	sc.decoder = src.NewStreamDecoder(&sc.opts)
	sc.encoder = dst.NewStreamEncoder(&sc.opts)
	return sc, nil
}

// Close releases the underlying decoder, encoder, and converter back into sync.Pools.
// It is safe to call Close multiple times; the converter must not be used afterward.
func (s *StreamConverter) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	if s.decoder != nil {
		s.decoder.Release()
		s.decoder = nil
	}
	if s.encoder != nil {
		s.encoder.Release()
		s.encoder = nil
	}
	s.cc.Ctx = nil
	s.cc.Options = nil
	s.cc.Diagnostics = nil
	s.opts = Options{}
	s.diagnostics.Reset()
	s.usage = ir.Usage{}
	s.hasUsage = false
	clear(s.frameBuf)
	s.frameBuf = s.frameBuf[:0]
	clear(s.anyBuf)
	s.anyBuf = s.anyBuf[:0]
	streamConverterPool.Put(s)
}

func (s *StreamConverter) bindCtx(ctx context.Context) *protocol.ConvertContext {
	if ctx == nil {
		ctx = context.Background()
	}
	s.cc.Ctx = ctx
	return &s.cc
}

func (s *StreamConverter) recordUsage(events []ir.StreamEvent) {
	for i := range events {
		if events[i].Usage != nil {
			s.hasUsage = true
			s.usage.MergeNonZero(events[i].Usage)
		}
	}
}

// Push converts one upstream typed DTO chunk into zero or more downstream typed DTO chunks.
func (s *StreamConverter) Push(ctx context.Context, chunk any) ([]any, error) {
	cc := s.bindCtx(ctx)
	events, err := s.decoder.DecodeChunk(cc, chunk)
	if err != nil {
		return nil, err
	}
	s.recordUsage(events)
	if len(events) == 0 {
		return nil, nil
	}
	if len(events) == 1 {
		return s.encoder.EncodeEvent(cc, events[0])
	}
	clear(s.anyBuf)
	s.anyBuf = s.anyBuf[:0]
	for i := range events {
		encoded, err := s.encoder.EncodeEvent(cc, events[i])
		if err != nil {
			return s.anyBuf, err
		}
		s.anyBuf = append(s.anyBuf, encoded...)
	}
	if len(s.anyBuf) == 0 {
		return nil, nil
	}
	out := make([]any, len(s.anyBuf))
	copy(out, s.anyBuf)
	return out, nil
}

// PushBytes converts one upstream SSE JSON payload into zero or more downstream SSE frames.
func (s *StreamConverter) PushBytes(ctx context.Context, data []byte) ([]StreamFrame, error) {
	cc := s.bindCtx(ctx)
	events, err := s.decoder.DecodeChunkBytes(cc, data)
	if err != nil {
		return nil, err
	}
	s.recordUsage(events)
	if len(events) == 0 {
		return nil, nil
	}
	if len(events) == 1 {
		return s.encoder.EncodeEventBytes(cc, events[0])
	}
	clear(s.frameBuf)
	s.frameBuf = s.frameBuf[:0]
	for i := range events {
		frames, err := s.encoder.EncodeEventBytes(cc, events[i])
		if err != nil {
			return s.frameBuf, err
		}
		s.frameBuf = append(s.frameBuf, frames...)
	}
	if len(s.frameBuf) == 0 {
		return nil, nil
	}
	out := make([]StreamFrame, len(s.frameBuf))
	copy(out, s.frameBuf)
	return out, nil
}

// Finalize flushes terminal events from both decoder and encoder as typed DTO chunks.
// Calling Finalize more than once is a safe no-op.
func (s *StreamConverter) Finalize(ctx context.Context) ([]any, error) {
	if s.finalized {
		return nil, nil
	}
	s.finalized = true

	cc := s.bindCtx(ctx)
	events, err := s.decoder.Finalize(cc)
	if err != nil {
		return nil, err
	}
	s.recordUsage(events)

	clear(s.anyBuf)
	s.anyBuf = s.anyBuf[:0]
	for i := range events {
		encoded, err := s.encoder.EncodeEvent(cc, events[i])
		if err != nil {
			return s.anyBuf, err
		}
		s.anyBuf = append(s.anyBuf, encoded...)
	}
	tail, err := s.encoder.Finalize(cc)
	if err != nil {
		return s.anyBuf, err
	}
	s.anyBuf = append(s.anyBuf, tail...)
	if len(s.anyBuf) == 0 {
		return nil, nil
	}
	out := make([]any, len(s.anyBuf))
	copy(out, s.anyBuf)
	return out, nil
}

// FinalizeBytes flushes terminal events from both decoder and encoder as serialized SSE frames.
func (s *StreamConverter) FinalizeBytes(ctx context.Context) ([]StreamFrame, error) {
	if s.finalized {
		return nil, nil
	}
	s.finalized = true

	cc := s.bindCtx(ctx)
	events, err := s.decoder.Finalize(cc)
	if err != nil {
		return nil, err
	}
	s.recordUsage(events)

	clear(s.frameBuf)
	s.frameBuf = s.frameBuf[:0]
	for i := range events {
		frames, err := s.encoder.EncodeEventBytes(cc, events[i])
		if err != nil {
			return s.frameBuf, err
		}
		s.frameBuf = append(s.frameBuf, frames...)
	}
	tail, err := s.encoder.FinalizeBytes(cc)
	if err != nil {
		return s.frameBuf, err
	}
	s.frameBuf = append(s.frameBuf, tail...)
	if len(s.frameBuf) == 0 {
		return nil, nil
	}
	out := make([]StreamFrame, len(s.frameBuf))
	copy(out, s.frameBuf)
	return out, nil
}

// Usage returns the accumulated token usage seen so far across the stream.
func (s *StreamConverter) Usage() *ir.Usage {
	if !s.hasUsage {
		return nil
	}
	cp := s.usage
	return &cp
}

// Diagnostics returns all deduplicated diagnostics collected across the stream.
func (s *StreamConverter) Diagnostics() []ir.Diagnostic {
	return s.diagnostics.Stamp(s.from, s.to)
}
