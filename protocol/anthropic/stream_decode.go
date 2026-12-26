package anthropic

import (
	"fmt"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type streamDecoder struct {
	opts       *protocol.Options
	started    bool
	stopped    bool
	blockTypes map[int]ir.ContentType
	baseUsage  *Usage
	ev         StreamEvent
	eventBuf   []ir.StreamEvent
}

var streamDecoderPool = sync.Pool{
	New: func() any {
		return &streamDecoder{
			blockTypes: make(map[int]ir.ContentType, 4),
			eventBuf:   make([]ir.StreamEvent, 0, 4),
		}
	},
}

func (a *Adapter) NewStreamDecoder(opts *protocol.Options) protocol.StreamDecoder {
	d := streamDecoderPool.Get().(*streamDecoder)
	d.opts = opts
	d.started = false
	d.stopped = false
	d.baseUsage = nil
	clear(d.blockTypes)
	return d
}

func (d *streamDecoder) Release() {
	d.opts = nil
	d.baseUsage = nil
	d.ev = StreamEvent{}
	clear(d.blockTypes)
	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]
	streamDecoderPool.Put(d)
}

func (d *streamDecoder) DecodeChunkBytes(c *protocol.ConvertContext, data []byte) ([]ir.StreamEvent, error) {
	d.ev = StreamEvent{}
	if err := codec.Unmarshal(data, &d.ev); err != nil {
		return nil, fmt.Errorf("anthropic: unmarshal stream event: %w", err)
	}
	return d.DecodeChunk(c, &d.ev)
}

func (d *streamDecoder) DecodeChunk(_ *protocol.ConvertContext, v any) ([]ir.StreamEvent, error) {
	ev, ok := v.(*StreamEvent)
	if !ok || ev == nil {
		return nil, fmt.Errorf("anthropic: expected *anthropic.StreamEvent, got %T", v)
	}

	idx := 0
	if ev.Index != nil {
		idx = *ev.Index
	}

	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]

	switch ev.Type {
	case "message_start":
		d.started = true
		se := ir.StreamEvent{Type: ir.StreamEventMessageStart}
		if ev.Message != nil {
			se.ID = ev.Message.ID
			se.Model = ev.Message.Model
			if ev.Message.Usage != nil {
				cp := *ev.Message.Usage
				d.baseUsage = &cp
				se.Usage = decodeUsage(d.baseUsage)
			}
		}
		d.eventBuf = append(d.eventBuf, se)
		return d.eventBuf, nil

	case "content_block_start":
		if ev.ContentBlock == nil {
			return nil, nil
		}
		cb := ev.ContentBlock
		switch cb.Type {
		case "thinking":
			d.blockTypes[idx] = ir.ContentTypeThinking
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: idx,
				BlockType:  ir.ContentTypeThinking,
				Signature:  cb.Signature,
			})
			if cb.Thinking != "" {
				d.eventBuf = append(d.eventBuf, ir.StreamEvent{
					Type:       ir.StreamEventThinkingDelta,
					BlockIndex: idx,
					Text:       cb.Thinking,
				})
			}
			return d.eventBuf, nil
		case "redacted_thinking":
			d.blockTypes[idx] = ir.ContentTypeRedactedThinking
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:             ir.StreamEventBlockStart,
				BlockIndex:       idx,
				BlockType:        ir.ContentTypeRedactedThinking,
				EncryptedContent: cb.Data,
			})
			return d.eventBuf, nil
		case "text":
			d.blockTypes[idx] = ir.ContentTypeText
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: idx,
				BlockType:  ir.ContentTypeText,
			})
			if cb.Text != "" {
				d.eventBuf = append(d.eventBuf, ir.StreamEvent{
					Type:       ir.StreamEventTextDelta,
					BlockIndex: idx,
					Text:       cb.Text,
				})
			}
			return d.eventBuf, nil
		case "tool_use":
			d.blockTypes[idx] = ir.ContentTypeToolCall
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: idx,
				BlockType:  ir.ContentTypeToolCall,
				ToolCallID: cb.ID,
				ToolName:   cb.Name,
			})
			return d.eventBuf, nil
		case "server_tool_use":
			d.blockTypes[idx] = ir.ContentTypeServerToolUse
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: idx,
				BlockType:  ir.ContentTypeServerToolUse,
				ToolCallID: cb.ID,
				ToolName:   cb.Name,
			})
			return d.eventBuf, nil
		default:
			if len(cb.Type) > 12 && cb.Type[len(cb.Type)-12:] == "_tool_result" {
				d.blockTypes[idx] = ir.ContentTypeServerToolResult
				raw, _ := codec.Marshal(cb)
				d.eventBuf = append(d.eventBuf, ir.StreamEvent{
					Type:       ir.StreamEventServerToolResult,
					BlockIndex: idx,
					BlockType:  ir.ContentTypeServerToolResult,
					ToolCallID: cb.ToolUseID,
					Part: &ir.ContentPart{
						Type: ir.ContentTypeServerToolResult,
						ServerToolResult: &ir.ServerToolResult{
							ToolUseID: cb.ToolUseID,
							Type:      cb.Type,
							IsError:   cb.IsError != nil && *cb.IsError,
							Raw:       raw,
						},
					},
				})
				return d.eventBuf, nil
			}
		}
		return nil, nil

	case "content_block_delta":
		if ev.Delta == nil {
			return nil, nil
		}
		switch ev.Delta.Type {
		case "text_delta":
			if ev.Delta.Text == "" {
				return nil, nil
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventTextDelta,
				BlockIndex: idx,
				Text:       ev.Delta.Text,
			})
			return d.eventBuf, nil
		case "thinking_delta":
			if ev.Delta.Thinking == "" {
				return nil, nil
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventThinkingDelta,
				BlockIndex: idx,
				Text:       ev.Delta.Thinking,
			})
			return d.eventBuf, nil
		case "signature_delta":
			if ev.Delta.Signature == "" {
				return nil, nil
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventSignatureDelta,
				BlockIndex: idx,
				Signature:  ev.Delta.Signature,
			})
			return d.eventBuf, nil
		case "input_json_delta":
			if ev.Delta.PartialJSON == "" {
				return nil, nil
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventToolCallDelta,
				BlockIndex: idx,
				BlockType:  d.blockTypes[idx],
				ToolArgs:   ev.Delta.PartialJSON,
			})
			return d.eventBuf, nil
		case "citations_delta":
			if ev.Delta.Citation == nil {
				return nil, nil
			}
			cits := decodeCitations([]Citation{*ev.Delta.Citation})
			if len(cits) == 0 {
				return nil, nil
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventCitationDelta,
				BlockIndex: idx,
				Citation:   &cits[0],
			})
			return d.eventBuf, nil
		}
		return nil, nil

	case "content_block_stop":
		bt := d.blockTypes[idx]
		delete(d.blockTypes, idx)
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventBlockStop,
			BlockIndex: idx,
			BlockType:  bt,
		})
		return d.eventBuf, nil

	case "message_delta":
		se := ir.StreamEvent{Type: ir.StreamEventMessageDelta}
		if ev.Delta != nil {
			if ev.Delta.StopReason != nil && *ev.Delta.StopReason != "" {
				se.StopReason = mapStopReasonToIR(*ev.Delta.StopReason)
			}
			if ev.Delta.StopSequence != nil {
				se.StopSequence = *ev.Delta.StopSequence
			}
		}
		if ev.Usage != nil {
			merged := mergeAnthropicStreamUsage(d.baseUsage, ev.Usage)
			d.baseUsage = merged
			se.Usage = decodeUsage(merged)
		}
		d.eventBuf = append(d.eventBuf, se)
		return d.eventBuf, nil

	case "message_stop":
		d.stopped = true
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{Type: ir.StreamEventMessageStop})
		return d.eventBuf, nil

	case "error":
		d.stopped = true
		se := &ir.StreamError{Message: "anthropic stream error"}
		if ev.Error != nil {
			se.Type = ev.Error.Type
			se.Message = ev.Error.Message
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{Type: ir.StreamEventError, Error: se})
		return d.eventBuf, nil

	case "ping":
		return nil, nil
	default:
		return nil, nil
	}
}

func (d *streamDecoder) Finalize(_ *protocol.ConvertContext) ([]ir.StreamEvent, error) {
	if !d.started || d.stopped {
		return nil, nil
	}
	d.stopped = true
	clear(d.eventBuf)
	d.eventBuf = append(d.eventBuf[:0],
		ir.StreamEvent{Type: ir.StreamEventMessageDelta, StopReason: ir.StopReasonEndTurn},
		ir.StreamEvent{Type: ir.StreamEventMessageStop},
	)
	return d.eventBuf, nil
}

func mergeAnthropicStreamUsage(base, delta *Usage) *Usage {
	out := &Usage{}
	if base != nil {
		*out = *base
	}
	if delta == nil {
		return out
	}
	if delta.InputTokens > 0 {
		out.InputTokens = delta.InputTokens
	}
	if delta.OutputTokens > 0 {
		out.OutputTokens = delta.OutputTokens
	}
	if delta.CacheCreationInputTokens > 0 {
		out.CacheCreationInputTokens = delta.CacheCreationInputTokens
	}
	if delta.CacheReadInputTokens > 0 {
		out.CacheReadInputTokens = delta.CacheReadInputTokens
	}
	if delta.CacheCreation != nil {
		out.CacheCreation = delta.CacheCreation
	}
	if delta.ServerToolUse != nil {
		out.ServerToolUse = delta.ServerToolUse
	}
	return out
}
