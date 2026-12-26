package responses

import (
	"fmt"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type streamDecoder struct {
	opts        *protocol.Options
	started     bool
	stopped     bool
	hasToolCall bool
	itemTypes   map[int]ir.ContentType // output_index -> block type
	itemCustom  map[int]bool
	ev          StreamEvent
	eventBuf    []ir.StreamEvent
}

var streamDecoderPool = sync.Pool{
	New: func() any {
		return &streamDecoder{
			itemTypes:  make(map[int]ir.ContentType, 4),
			itemCustom: make(map[int]bool, 4),
			eventBuf:   make([]ir.StreamEvent, 0, 4),
		}
	},
}

func (a *Adapter) NewStreamDecoder(opts *protocol.Options) protocol.StreamDecoder {
	d := streamDecoderPool.Get().(*streamDecoder)
	d.opts = opts
	d.started = false
	d.stopped = false
	d.hasToolCall = false
	clear(d.itemTypes)
	clear(d.itemCustom)
	return d
}

func (d *streamDecoder) Release() {
	d.opts = nil
	d.ev = StreamEvent{}
	clear(d.itemTypes)
	clear(d.itemCustom)
	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]
	streamDecoderPool.Put(d)
}

func (d *streamDecoder) DecodeChunkBytes(c *protocol.ConvertContext, data []byte) ([]ir.StreamEvent, error) {
	d.ev = StreamEvent{}
	if err := codec.Unmarshal(data, &d.ev); err != nil {
		return nil, fmt.Errorf("openai/responses: unmarshal stream event: %w", err)
	}
	return d.DecodeChunk(c, &d.ev)
}

func (d *streamDecoder) DecodeChunk(_ *protocol.ConvertContext, v any) ([]ir.StreamEvent, error) {
	ev, ok := v.(*StreamEvent)
	if !ok || ev == nil {
		return nil, fmt.Errorf("openai/responses: expected *responses.StreamEvent, got %T", v)
	}

	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]

	switch ev.Type {
	case "response.created":
		if d.started {
			return nil, nil
		}
		d.started = true
		se := ir.StreamEvent{Type: ir.StreamEventMessageStart}
		if ev.Response != nil {
			se.ID = ev.Response.ID
			se.Model = ev.Response.Model
			se.CreatedAt = ev.Response.CreatedAt
			se.ServiceTier = ev.Response.ServiceTier
			se.Usage = decodeUsage(ev.Response.Usage)
		}
		d.eventBuf = append(d.eventBuf, se)
		return d.eventBuf, nil

	case "response.output_item.added":
		if ev.Item == nil {
			return nil, nil
		}
		switch ev.Item.Type {
		case "reasoning":
			d.itemTypes[ev.OutputIndex] = ir.ContentTypeThinking
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:             ir.StreamEventBlockStart,
				BlockIndex:       ev.OutputIndex,
				BlockType:        ir.ContentTypeThinking,
				EncryptedContent: ev.Item.EncryptedContent,
			})
			return d.eventBuf, nil
		case "message":
			d.itemTypes[ev.OutputIndex] = ir.ContentTypeText
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: ev.OutputIndex,
				BlockType:  ir.ContentTypeText,
			})
			return d.eventBuf, nil
		case "function_call":
			d.hasToolCall = true
			d.itemTypes[ev.OutputIndex] = ir.ContentTypeToolCall
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: ev.OutputIndex,
				BlockType:  ir.ContentTypeToolCall,
				ToolItemID: ev.Item.ID,
				ToolCallID: ev.Item.CallID,
				ToolName:   ev.Item.Name,
			})
			return d.eventBuf, nil
		case "custom_tool_call":
			d.hasToolCall = true
			d.itemTypes[ev.OutputIndex] = ir.ContentTypeToolCall
			d.itemCustom[ev.OutputIndex] = true
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:         ir.StreamEventBlockStart,
				BlockIndex:   ev.OutputIndex,
				BlockType:    ir.ContentTypeToolCall,
				ToolItemID:   ev.Item.ID,
				ToolCallID:   ev.Item.CallID,
				ToolName:     ev.Item.Name,
				ToolIsCustom: true,
			})
			return d.eventBuf, nil
		case "web_search_call":
			d.itemTypes[ev.OutputIndex] = ir.ContentTypeServerToolUse
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventBlockStart,
				BlockIndex: ev.OutputIndex,
				BlockType:  ir.ContentTypeServerToolUse,
				ToolItemID: ev.Item.ID,
				ToolCallID: ev.Item.ID,
				ToolName:   "web_search",
			})
			return d.eventBuf, nil
		}
		return nil, nil

	case "response.output_text.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventTextDelta,
			BlockIndex: ev.OutputIndex,
			Text:       ev.Delta,
		})
		return d.eventBuf, nil

	case "response.refusal.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventRefusalDelta,
			BlockIndex: ev.OutputIndex,
			Text:       ev.Delta,
		})
		return d.eventBuf, nil

	case "response.reasoning_text.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventThinkingDelta,
			BlockIndex: ev.OutputIndex,
			Text:       ev.Delta,
		})
		return d.eventBuf, nil

	case "response.reasoning_summary_text.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventThinkingSummaryDelta,
			BlockIndex: ev.OutputIndex,
			Text:       ev.Delta,
		})
		return d.eventBuf, nil

	case "response.function_call_arguments.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventToolCallDelta,
			BlockIndex: ev.OutputIndex,
			ToolArgs:   ev.Delta,
		})
		return d.eventBuf, nil

	case "response.custom_tool_call_input.delta":
		if ev.Delta == "" {
			return nil, nil
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:         ir.StreamEventToolCallDelta,
			BlockIndex:   ev.OutputIndex,
			ToolArgs:     ev.Delta,
			ToolIsCustom: true,
		})
		return d.eventBuf, nil

	case "response.output_text.annotation.added":
		if ev.Annotation == nil {
			return nil, nil
		}
		start, end := ev.Annotation.StartIndex, ev.Annotation.EndIndex
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventCitationDelta,
			BlockIndex: ev.OutputIndex,
			Citation: &ir.Citation{
				Type:       ev.Annotation.Type,
				URL:        ev.Annotation.URL,
				Title:      ev.Annotation.Title,
				StartIndex: &start,
				EndIndex:   &end,
			},
		})
		return d.eventBuf, nil

	case "response.output_item.done":
		if ev.Item != nil && ev.Item.Type == "image_generation_call" && ev.Item.Result != "" {
			mt := "image/png"
			if ev.Item.OutputFormat != "" {
				mt = "image/" + ev.Item.OutputFormat
			}
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventMediaDelta,
				BlockIndex: ev.OutputIndex,
				BlockType:  ir.ContentTypeImage,
				Media: &ir.MediaSource{
					Type:      ir.MediaSourceBase64,
					MediaType: mt,
					Data:      ev.Item.Result,
				},
			})
			return d.eventBuf, nil
		}
		bt, ok := d.itemTypes[ev.OutputIndex]
		if !ok {
			return nil, nil
		}
		delete(d.itemTypes, ev.OutputIndex)
		delete(d.itemCustom, ev.OutputIndex)
		if bt == ir.ContentTypeServerToolUse && ev.Item != nil && len(ev.Item.Action) > 0 {
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{
				Type:       ir.StreamEventToolCallDelta,
				BlockIndex: ev.OutputIndex,
				BlockType:  ir.ContentTypeServerToolUse,
				ToolCallID: ev.Item.ID,
				ToolArgs:   string(ev.Item.Action),
			})
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:       ir.StreamEventBlockStop,
			BlockIndex: ev.OutputIndex,
			BlockType:  bt,
		})
		return d.eventBuf, nil

	case "response.completed", "response.incomplete":
		d.stopped = true
		var usage *ir.Usage
		incompleteReason := ""
		status := "completed"
		if ev.Response != nil {
			usage = decodeUsage(ev.Response.Usage)
			status = ev.Response.Status
			if ev.Response.IncompleteDetails != nil {
				incompleteReason = ev.Response.IncompleteDetails.Reason
			}
		}
		if usage != nil {
			d.eventBuf = append(d.eventBuf, ir.StreamEvent{Type: ir.StreamEventUsage, Usage: usage})
		}
		stop := mapStatusToStopReason(status, incompleteReason, d.hasToolCall, false)
		d.eventBuf = append(d.eventBuf,
			ir.StreamEvent{Type: ir.StreamEventMessageDelta, StopReason: stop, Usage: usage},
			ir.StreamEvent{Type: ir.StreamEventMessageStop},
		)
		return d.eventBuf, nil

	case "response.failed", "error":
		d.stopped = true
		msg := ev.Message
		if msg == "" && len(ev.Error) > 0 {
			msg = string(ev.Error)
		}
		if msg == "" && ev.Response != nil && len(ev.Response.Error) > 0 {
			msg = string(ev.Response.Error)
		}
		d.eventBuf = append(d.eventBuf, ir.StreamEvent{
			Type:  ir.StreamEventError,
			Error: &ir.StreamError{Code: ev.Code, Message: msg},
		})
		return d.eventBuf, nil

	default:
		return nil, nil
	}
}

func (d *streamDecoder) Finalize(_ *protocol.ConvertContext) ([]ir.StreamEvent, error) {
	if !d.started || d.stopped {
		return nil, nil
	}
	d.stopped = true
	stop := ir.StopReasonEndTurn
	if d.hasToolCall {
		stop = ir.StopReasonToolUse
	}
	clear(d.eventBuf)
	d.eventBuf = append(d.eventBuf[:0],
		ir.StreamEvent{Type: ir.StreamEventMessageDelta, StopReason: stop},
		ir.StreamEvent{Type: ir.StreamEventMessageStop},
	)
	return d.eventBuf, nil
}
