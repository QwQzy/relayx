package anthropic

import (
	"encoding/json"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type streamEncoder struct {
	opts         *protocol.Options
	id           string
	model        string
	started      bool
	finalized    bool
	hasToolUse   bool
	stopReason   ir.StopReason
	stopSequence string
	usage        ir.Usage
	hasUsage     bool

	nextIdx    int
	openBlocks map[int]int // canonical blockIndex -> anthropic content_block index

	scratchIdx   int
	scratchDelta StreamDelta
	scratchEv    StreamEvent
}

var streamEncoderPool = sync.Pool{
	New: func() any {
		return &streamEncoder{
			openBlocks: make(map[int]int, 4),
		}
	},
}

func (a *Adapter) NewStreamEncoder(opts *protocol.Options) protocol.StreamEncoder {
	enc := streamEncoderPool.Get().(*streamEncoder)
	enc.opts = opts
	enc.id = ""
	enc.model = ""
	enc.started = false
	enc.finalized = false
	enc.hasToolUse = false
	enc.stopReason = ir.StopReasonUnknown
	enc.stopSequence = ""
	enc.usage = ir.Usage{}
	enc.hasUsage = false
	enc.nextIdx = 0
	clear(enc.openBlocks)
	if opts != nil {
		enc.id = opts.StreamID
		enc.model = opts.StreamModel
	}
	if enc.id == "" {
		enc.id = "msg_relayx"
	}
	return enc
}

func (e *streamEncoder) Release() {
	e.opts = nil
	e.id = ""
	e.model = ""
	e.stopSequence = ""
	e.usage = ir.Usage{}
	e.hasUsage = false
	e.scratchDelta = StreamDelta{}
	e.scratchEv = StreamEvent{}
	clear(e.openBlocks)
	streamEncoderPool.Put(e)
}

func (e *streamEncoder) mergeUsage(u *ir.Usage) {
	if u == nil {
		return
	}
	e.hasUsage = true
	e.usage.MergeNonZero(u)
}

func (e *streamEncoder) ensureStarted(out *[]any) {
	if e.started {
		return
	}
	e.started = true
	initUsage := &Usage{}
	if e.hasUsage {
		initUsage = encodeUsage(&e.usage)
		initUsage.OutputTokens = 0
	}
	*out = append(*out, &StreamEvent{
		Type: "message_start",
		Message: &Response{
			ID:      e.id,
			Type:    "message",
			Role:    "assistant",
			Model:   e.model,
			Content: []ContentBlock{},
			Usage:   initUsage,
		},
	})
}

func (e *streamEncoder) ensureBlock(canonicalIdx int, bt ir.ContentType, ev ir.StreamEvent, out *[]any) int {
	if idx, ok := e.openBlocks[canonicalIdx]; ok {
		return idx
	}
	idx := e.nextIdx
	e.nextIdx++
	e.openBlocks[canonicalIdx] = idx

	var cb *ContentBlock
	switch bt {
	case ir.ContentTypeThinking:
		cb = &ContentBlock{Type: "thinking", Thinking: "", Signature: ev.Signature}
	case ir.ContentTypeRedactedThinking:
		cb = &ContentBlock{Type: "redacted_thinking", Data: ev.EncryptedContent}
	case ir.ContentTypeToolCall:
		e.hasToolUse = true
		id := ev.ToolCallID
		if id == "" {
			id = ev.ToolItemID
		}
		cb = &ContentBlock{Type: "tool_use", ID: id, Name: ev.ToolName, Input: json.RawMessage(`{}`)}
	case ir.ContentTypeServerToolUse:
		id := ev.ToolCallID
		if id == "" {
			id = ev.ToolItemID
		}
		name := ev.ToolName
		if name == "" {
			name = "web_search"
		}
		cb = &ContentBlock{Type: "server_tool_use", ID: id, Name: name, Input: json.RawMessage(`{}`)}
	default:
		cb = &ContentBlock{Type: "text", Text: ""}
	}

	idxCopy := idx
	*out = append(*out, &StreamEvent{
		Type:         "content_block_start",
		Index:        &idxCopy,
		ContentBlock: cb,
	})
	return idx
}

func (e *streamEncoder) closeBlock(canonicalIdx int, out *[]any) {
	idx, ok := e.openBlocks[canonicalIdx]
	if !ok {
		return
	}
	delete(e.openBlocks, canonicalIdx)
	idxCopy := idx
	*out = append(*out, &StreamEvent{
		Type:  "content_block_stop",
		Index: &idxCopy,
	})
}

func (e *streamEncoder) EncodeEvent(c *protocol.ConvertContext, ev ir.StreamEvent) ([]any, error) {
	var out []any

	switch ev.Type {
	case ir.StreamEventMessageStart:
		if ev.ID != "" {
			e.id = ev.ID
		}
		if ev.Model != "" {
			e.model = ev.Model
		}
		e.mergeUsage(ev.Usage)
		e.ensureStarted(&out)

	case ir.StreamEventBlockStart:
		e.ensureStarted(&out)
		e.ensureBlock(ev.BlockIndex, ev.BlockType, ev, &out)

	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		idx := e.ensureBlock(ev.BlockIndex, ir.ContentTypeThinking, ev, &out)
		idxCopy := idx
		out = append(out, &StreamEvent{
			Type:  "content_block_delta",
			Index: &idxCopy,
			Delta: &StreamDelta{Type: "thinking_delta", Thinking: ev.Text},
		})

	case ir.StreamEventSignatureDelta:
		if ev.Signature == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		idx := e.ensureBlock(ev.BlockIndex, ir.ContentTypeThinking, ev, &out)
		idxCopy := idx
		out = append(out, &StreamEvent{
			Type:  "content_block_delta",
			Index: &idxCopy,
			Delta: &StreamDelta{Type: "signature_delta", Signature: ev.Signature},
		})

	case ir.StreamEventTextDelta, ir.StreamEventRefusalDelta:
		if ev.Text == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		idx := e.ensureBlock(ev.BlockIndex, ir.ContentTypeText, ev, &out)
		idxCopy := idx
		out = append(out, &StreamEvent{
			Type:  "content_block_delta",
			Index: &idxCopy,
			Delta: &StreamDelta{Type: "text_delta", Text: ev.Text},
		})

	case ir.StreamEventToolCallDelta:
		if ev.ToolArgs == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		bt := ir.ContentTypeToolCall
		if ev.BlockType == ir.ContentTypeServerToolUse {
			bt = ir.ContentTypeServerToolUse
		}
		idx := e.ensureBlock(ev.BlockIndex, bt, ev, &out)
		idxCopy := idx
		out = append(out, &StreamEvent{
			Type:  "content_block_delta",
			Index: &idxCopy,
			Delta: &StreamDelta{Type: "input_json_delta", PartialJSON: ev.ToolArgs},
		})

	case ir.StreamEventServerToolResult:
		if ev.Part != nil && ev.Part.ServerToolResult != nil {
			e.ensureStarted(&out)
			idx := e.nextIdx
			e.nextIdx++
			var cb ContentBlock
			if len(ev.Part.ServerToolResult.Raw) > 0 && codec.Unmarshal(ev.Part.ServerToolResult.Raw, &cb) == nil && cb.Type != "" {
			} else {
				cb = ContentBlock{
					Type:      ev.Part.ServerToolResult.Type,
					ToolUseID: ev.Part.ServerToolResult.ToolUseID,
				}
			}
			idxCopy := idx
			out = append(out,
				&StreamEvent{Type: "content_block_start", Index: &idxCopy, ContentBlock: &cb},
				&StreamEvent{Type: "content_block_stop", Index: &idxCopy},
			)
		}

	case ir.StreamEventCitationDelta:
		if ev.Citation == nil {
			return nil, nil
		}
		e.ensureStarted(&out)
		idx := e.ensureBlock(ev.BlockIndex, ir.ContentTypeText, ev, &out)
		cits := encodeCitations([]ir.Citation{*ev.Citation})
		if len(cits) > 0 {
			idxCopy := idx
			out = append(out, &StreamEvent{
				Type:  "content_block_delta",
				Index: &idxCopy,
				Delta: &StreamDelta{Type: "citations_delta", Citation: &cits[0]},
			})
		}

	case ir.StreamEventBlockStop:
		e.closeBlock(ev.BlockIndex, &out)

	case ir.StreamEventUsage:
		e.mergeUsage(ev.Usage)

	case ir.StreamEventMessageDelta:
		if ev.StopReason != ir.StopReasonUnknown {
			e.stopReason = ev.StopReason
		}
		if ev.StopSequence != "" {
			e.stopSequence = ev.StopSequence
		}
		e.mergeUsage(ev.Usage)

	case ir.StreamEventError:
		e.finalized = true
		errType := "api_error"
		msg := "stream error"
		if ev.Error != nil {
			if ev.Error.Type != "" {
				errType = ev.Error.Type
			}
			if ev.Error.Message != "" {
				msg = ev.Error.Message
			}
		}
		out = append(out, &StreamEvent{
			Type:  "error",
			Error: &APIError{Type: errType, Message: msg},
		})

	case ir.StreamEventMessageStop:
		tail, err := e.Finalize(c)
		if err != nil {
			return out, err
		}
		out = append(out, tail...)
	}

	return out, nil
}

func (e *streamEncoder) EncodeEventBytes(c *protocol.ConvertContext, ev ir.StreamEvent) ([]protocol.StreamFrame, error) {
	if e.started {
		if idx, ok := e.openBlocks[ev.BlockIndex]; ok {
			switch ev.Type {
			case ir.StreamEventTextDelta, ir.StreamEventRefusalDelta:
				if ev.Text == "" {
					return nil, nil
				}
				return e.marshalScratchDelta(idx, StreamDelta{Type: "text_delta", Text: ev.Text})
			case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
				if ev.Text == "" {
					return nil, nil
				}
				return e.marshalScratchDelta(idx, StreamDelta{Type: "thinking_delta", Thinking: ev.Text})
			case ir.StreamEventSignatureDelta:
				if ev.Signature == "" {
					return nil, nil
				}
				return e.marshalScratchDelta(idx, StreamDelta{Type: "signature_delta", Signature: ev.Signature})
			case ir.StreamEventToolCallDelta:
				if ev.ToolArgs == "" {
					return nil, nil
				}
				return e.marshalScratchDelta(idx, StreamDelta{Type: "input_json_delta", PartialJSON: ev.ToolArgs})
			}
		}
	}

	items, err := e.EncodeEvent(c, ev)
	if err != nil {
		return nil, err
	}
	return marshalStreamEvents(items)
}

func (e *streamEncoder) marshalScratchDelta(idx int, delta StreamDelta) ([]protocol.StreamFrame, error) {
	e.scratchIdx = idx
	e.scratchDelta = delta
	e.scratchEv = StreamEvent{
		Type:  "content_block_delta",
		Index: &e.scratchIdx,
		Delta: &e.scratchDelta,
	}
	b, err := codec.Marshal(&e.scratchEv)
	if err != nil {
		return nil, err
	}
	return []protocol.StreamFrame{{Event: "content_block_delta", Data: b}}, nil
}

func (e *streamEncoder) Finalize(_ *protocol.ConvertContext) ([]any, error) {
	if e.finalized {
		return nil, nil
	}
	e.finalized = true

	var out []any
	e.ensureStarted(&out)

	for i := 0; i < e.nextIdx; i++ {
		for canonicalIdx, anthIdx := range e.openBlocks {
			if anthIdx == i {
				e.closeBlock(canonicalIdx, &out)
				break
			}
		}
	}

	sr := mapIRStopReasonToAnthropic(e.stopReason, e.hasToolUse)
	delta := &StreamDelta{StopReason: &sr}
	if e.stopSequence != "" {
		ss := e.stopSequence
		delta.StopSequence = &ss
	}

	var u *Usage
	if e.hasUsage {
		u = encodeUsage(&e.usage)
	} else {
		u = &Usage{}
	}

	out = append(out,
		&StreamEvent{
			Type:  "message_delta",
			Delta: delta,
			Usage: u,
		},
		&StreamEvent{
			Type: "message_stop",
		},
	)
	return out, nil
}

func (e *streamEncoder) FinalizeBytes(c *protocol.ConvertContext) ([]protocol.StreamFrame, error) {
	items, err := e.Finalize(c)
	if err != nil {
		return nil, err
	}
	return marshalStreamEvents(items)
}

func marshalStreamEvents(items []any) ([]protocol.StreamFrame, error) {
	if len(items) == 0 {
		return nil, nil
	}
	frames := make([]protocol.StreamFrame, 0, len(items))
	for _, it := range items {
		ev, ok := it.(*StreamEvent)
		if !ok {
			continue
		}
		b, err := codec.Marshal(ev)
		if err != nil {
			return nil, err
		}
		frames = append(frames, protocol.StreamFrame{
			Event: ev.Type,
			Data:  b,
		})
	}
	return frames, nil
}
