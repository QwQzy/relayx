package chat

import (
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
	"github.com/qwqzy/relayx/protocol/openai"
)

type streamEncoder struct {
	opts          *protocol.Options
	id            string
	model         string
	created       int64
	serviceTier   string
	roleSent      bool
	finishSent    bool
	finalized     bool
	toolIndexByID map[int]int // canonical blockIndex -> chat tool_call index
	nextToolIdx   int
	lastUsage     ir.Usage
	hasUsage      bool
	// Reusable scratch structures for byte-encoding hot path (eliminates per-delta struct allocations).
	scratchChunk   StreamChunk
	scratchChoices [1]StreamChoice
	scratchTools   [1]StreamToolCall
	scratchFn      FunctionCallBody
	scratchCustom  CustomCallBody
}

var streamEncoderPool = sync.Pool{
	New: func() any {
		return &streamEncoder{
			toolIndexByID: make(map[int]int, 4),
		}
	},
}

func (a *Adapter) NewStreamEncoder(opts *protocol.Options) protocol.StreamEncoder {
	enc := streamEncoderPool.Get().(*streamEncoder)
	enc.opts = opts
	enc.id = ""
	enc.model = ""
	enc.created = 0
	enc.serviceTier = ""
	enc.roleSent = false
	enc.finishSent = false
	enc.finalized = false
	enc.nextToolIdx = 0
	enc.lastUsage = ir.Usage{}
	enc.hasUsage = false
	clear(enc.toolIndexByID)
	if opts != nil {
		enc.id = opts.StreamID
		enc.model = opts.StreamModel
		enc.created = opts.StreamCreatedAt
	}
	return enc
}

func (e *streamEncoder) Release() {
	e.opts = nil
	e.id = ""
	e.model = ""
	e.serviceTier = ""
	e.lastUsage = ir.Usage{}
	e.hasUsage = false
	e.scratchChunk = StreamChunk{}
	e.scratchChoices[0] = StreamChoice{}
	e.scratchTools[0] = StreamToolCall{}
	e.scratchFn = FunctionCallBody{}
	e.scratchCustom = CustomCallBody{}
	clear(e.toolIndexByID)
	streamEncoderPool.Put(e)
}

func (e *streamEncoder) baseChunk() *StreamChunk {
	return &StreamChunk{
		ID:          e.id,
		Object:      "chat.completion.chunk",
		Created:     e.created,
		Model:       e.model,
		ServiceTier: e.serviceTier,
	}
}

func (e *streamEncoder) marshalScratch(candIdx int, delta StreamDelta, finish *string) ([]protocol.StreamFrame, error) {
	e.scratchChoices[0] = StreamChoice{
		Index:        candIdx,
		Delta:        delta,
		FinishReason: finish,
	}
	e.scratchChunk = StreamChunk{
		ID:          e.id,
		Object:      "chat.completion.chunk",
		Created:     e.created,
		Model:       e.model,
		ServiceTier: e.serviceTier,
		Choices:     e.scratchChoices[:],
	}
	b, err := codec.Marshal(&e.scratchChunk)
	if err != nil {
		return nil, err
	}
	return []protocol.StreamFrame{{Data: b}}, nil
}

func (e *streamEncoder) ensureRole(delta *StreamDelta) {
	if !e.roleSent {
		e.roleSent = true
		delta.Role = "assistant"
	}
}

func (e *streamEncoder) mergeUsage(u *ir.Usage) {
	if u == nil {
		return
	}
	e.hasUsage = true
	e.lastUsage.MergeNonZero(u)
}

func (e *streamEncoder) EncodeEvent(c *protocol.ConvertContext, ev ir.StreamEvent) ([]any, error) {
	switch ev.Type {
	case ir.StreamEventMessageStart:
		if ev.ID != "" {
			e.id = ev.ID
		}
		if ev.Model != "" {
			e.model = ev.Model
		}
		if ev.CreatedAt > 0 {
			e.created = ev.CreatedAt
		}
		if ev.ServiceTier != "" {
			e.serviceTier = ev.ServiceTier
		}
		e.mergeUsage(ev.Usage)
		if !e.roleSent {
			e.roleSent = true
			empty := ""
			ch := e.baseChunk()
			ch.Choices = []StreamChoice{{
				Index: 0,
				Delta: StreamDelta{Role: "assistant", Content: &empty},
			}}
			return []any{ch}, nil
		}
		return nil, nil

	case ir.StreamEventBlockStart:
		if ev.BlockType == ir.ContentTypeToolCall {
			toolIdx := e.nextToolIdx
			e.nextToolIdx++
			e.toolIndexByID[ev.BlockIndex] = toolIdx
			tc := StreamToolCall{
				Index: toolIdx,
				ID:    ev.ToolCallID,
			}
			if ev.ToolIsCustom {
				tc.Type = "custom"
				tc.Custom = &CustomCallBody{Name: ev.ToolName}
			} else {
				tc.Type = "function"
				tc.Function = &FunctionCallBody{Name: ev.ToolName}
			}
			delta := StreamDelta{ToolCalls: []StreamToolCall{tc}}
			e.ensureRole(&delta)
			ch := e.baseChunk()
			ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
			return []any{ch}, nil
		}
		return nil, nil

	case ir.StreamEventTextDelta:
		if ev.Text == "" {
			return nil, nil
		}
		txt := ev.Text
		delta := StreamDelta{Content: &txt}
		e.ensureRole(&delta)
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
		return []any{ch}, nil

	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		txt := ev.Text
		delta := StreamDelta{ReasoningContent: &txt}
		e.ensureRole(&delta)
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
		return []any{ch}, nil

	case ir.StreamEventRefusalDelta:
		if ev.Text == "" {
			return nil, nil
		}
		txt := ev.Text
		delta := StreamDelta{Refusal: &txt}
		e.ensureRole(&delta)
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
		return []any{ch}, nil

	case ir.StreamEventToolCallDelta:
		if ev.ToolArgs == "" {
			return nil, nil
		}
		toolIdx, ok := e.toolIndexByID[ev.BlockIndex]
		if !ok {
			toolIdx = e.nextToolIdx
			e.nextToolIdx++
			e.toolIndexByID[ev.BlockIndex] = toolIdx
		}
		tc := StreamToolCall{Index: toolIdx}
		if ev.ToolIsCustom {
			tc.Custom = &CustomCallBody{Input: ev.ToolArgs}
		} else {
			tc.Function = &FunctionCallBody{Arguments: ev.ToolArgs}
		}
		delta := StreamDelta{ToolCalls: []StreamToolCall{tc}}
		e.ensureRole(&delta)
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
		return []any{ch}, nil

	case ir.StreamEventCitationDelta:
		if ev.Citation == nil || ev.Citation.URL == "" {
			return nil, nil
		}
		delta := StreamDelta{Annotations: encodeAnnotations([]ir.Citation{*ev.Citation})}
		e.ensureRole(&delta)
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
		return []any{ch}, nil

	case ir.StreamEventMediaDelta:
		if ev.Media == nil {
			return nil, nil
		}
		if ev.BlockType == ir.ContentTypeAudio {
			delta := StreamDelta{
				Audio: &AudioOutput{
					ID:         ev.Media.AudioID,
					Data:       ev.Media.Data,
					ExpiresAt:  ev.Media.AudioExpiresAt,
					Transcript: ev.Media.AudioTranscript,
				},
			}
			e.ensureRole(&delta)
			ch := e.baseChunk()
			ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
			return []any{ch}, nil
		}
		if ev.BlockType == ir.ContentTypeImage && ev.Media.Data != "" {
			mt := ev.Media.MediaType
			if mt == "" {
				mt = "image/png"
			}
			md := "![image](" + ir.FormatDataURI(mt, ev.Media.Data) + ")"
			delta := StreamDelta{Content: &md}
			e.ensureRole(&delta)
			ch := e.baseChunk()
			ch.Choices = []StreamChoice{{Index: ev.CandidateIndex, Delta: delta}}
			return []any{ch}, nil
		}
		return nil, nil

	case ir.StreamEventUsage:
		e.mergeUsage(ev.Usage)
		return nil, nil

	case ir.StreamEventMessageDelta:
		e.mergeUsage(ev.Usage)
		if ev.StopReason != ir.StopReasonUnknown {
			finish := openai.MapIRStopReasonToChat(ev.StopReason)
			e.finishSent = true
			ch := e.baseChunk()
			ch.Choices = []StreamChoice{{
				Index:        ev.CandidateIndex,
				Delta:        StreamDelta{},
				FinishReason: &finish,
			}}
			return []any{ch}, nil
		}
		return nil, nil

	case ir.StreamEventMessageStop:
		return e.Finalize(c)

	default:
		return nil, nil
	}
}

func (e *streamEncoder) EncodeEventBytes(c *protocol.ConvertContext, ev ir.StreamEvent) ([]protocol.StreamFrame, error) {
	switch ev.Type {
	case ir.StreamEventTextDelta:
		if ev.Text == "" {
			return nil, nil
		}
		txt := ev.Text
		delta := StreamDelta{Content: &txt}
		e.ensureRole(&delta)
		return e.marshalScratch(ev.CandidateIndex, delta, nil)

	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		txt := ev.Text
		delta := StreamDelta{ReasoningContent: &txt}
		e.ensureRole(&delta)
		return e.marshalScratch(ev.CandidateIndex, delta, nil)

	case ir.StreamEventToolCallDelta:
		if ev.ToolArgs == "" {
			return nil, nil
		}
		toolIdx, ok := e.toolIndexByID[ev.BlockIndex]
		if !ok {
			toolIdx = e.nextToolIdx
			e.nextToolIdx++
			e.toolIndexByID[ev.BlockIndex] = toolIdx
		}
		e.scratchTools[0] = StreamToolCall{Index: toolIdx}
		if ev.ToolIsCustom {
			e.scratchCustom = CustomCallBody{Input: ev.ToolArgs}
			e.scratchTools[0].Custom = &e.scratchCustom
		} else {
			e.scratchFn = FunctionCallBody{Arguments: ev.ToolArgs}
			e.scratchTools[0].Function = &e.scratchFn
		}
		delta := StreamDelta{ToolCalls: e.scratchTools[:]}
		e.ensureRole(&delta)
		return e.marshalScratch(ev.CandidateIndex, delta, nil)
	}

	chunks, err := e.EncodeEvent(c, ev)
	if err != nil {
		return nil, err
	}
	return marshalChunks(chunks)
}

func (e *streamEncoder) Finalize(_ *protocol.ConvertContext) ([]any, error) {
	if e.finalized {
		return nil, nil
	}
	e.finalized = true

	var out []any
	if !e.finishSent {
		finish := "stop"
		if e.nextToolIdx > 0 {
			finish = "tool_calls"
		}
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{{
			Index:        0,
			Delta:        StreamDelta{},
			FinishReason: &finish,
		}}
		out = append(out, ch)
		e.finishSent = true
	}

	includeUsage := e.opts != nil && e.opts.StreamIncludeUsage
	if includeUsage && e.hasUsage {
		ch := e.baseChunk()
		ch.Choices = []StreamChoice{}
		ch.Usage = encodeUsage(&e.lastUsage)
		out = append(out, ch)
	}
	return out, nil
}

func (e *streamEncoder) FinalizeBytes(c *protocol.ConvertContext) ([]protocol.StreamFrame, error) {
	chunks, err := e.Finalize(c)
	if err != nil {
		return nil, err
	}
	return marshalChunks(chunks)
}

func marshalChunks(chunks []any) ([]protocol.StreamFrame, error) {
	if len(chunks) == 0 {
		return nil, nil
	}
	frames := make([]protocol.StreamFrame, 0, len(chunks))
	for _, ch := range chunks {
		b, err := codec.Marshal(ch)
		if err != nil {
			return nil, err
		}
		frames = append(frames, protocol.StreamFrame{Data: b})
	}
	return frames, nil
}
