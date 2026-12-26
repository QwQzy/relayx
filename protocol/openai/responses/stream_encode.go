package responses

import (
	"encoding/json"
	"strconv"
	"strings"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type activeBlock struct {
	outputIndex int
	itemID      string
	blockType   ir.ContentType
	callID      string
	toolName    string
	namespace   string
	isCustom    bool
	buf         strings.Builder
	annotations []Annotation
	closed      bool
}

type streamEncoder struct {
	opts        *protocol.Options
	id          string
	model       string
	createdAt   int64
	serviceTier string
	seq         int
	started     bool
	finalized   bool
	stopReason  ir.StopReason
	usage       ir.Usage
	hasUsage    bool

	nextOutIdx int
	blocks     map[int]*activeBlock
	output     []OutputItem
	scratchEv  StreamEvent
}

var streamEncoderPool = sync.Pool{
	New: func() any {
		return &streamEncoder{
			blocks: make(map[int]*activeBlock, 4),
			output: make([]OutputItem, 0, 4),
		}
	},
}

func (a *Adapter) NewStreamEncoder(opts *protocol.Options) protocol.StreamEncoder {
	enc := streamEncoderPool.Get().(*streamEncoder)
	enc.opts = opts
	enc.id = ""
	enc.model = ""
	enc.createdAt = 0
	enc.serviceTier = ""
	enc.seq = 0
	enc.started = false
	enc.finalized = false
	enc.stopReason = ir.StopReasonUnknown
	enc.usage = ir.Usage{}
	enc.hasUsage = false
	enc.nextOutIdx = 0
	clear(enc.blocks)
	clear(enc.output)
	enc.output = enc.output[:0]
	if opts != nil {
		enc.id = opts.StreamID
		enc.model = opts.StreamModel
		enc.createdAt = opts.StreamCreatedAt
	}
	if enc.id == "" {
		enc.id = "resp_relayx"
	}
	return enc
}

func (e *streamEncoder) Release() {
	e.opts = nil
	e.id = ""
	e.model = ""
	e.serviceTier = ""
	e.usage = ir.Usage{}
	e.hasUsage = false
	e.scratchEv = StreamEvent{}
	clear(e.blocks)
	clear(e.output)
	e.output = e.output[:0]
	streamEncoderPool.Put(e)
}

func (e *streamEncoder) stamp(ev *StreamEvent) *StreamEvent {
	if e.opts != nil && e.opts.EmitSequenceNumber {
		ev.SequenceNumber = e.seq
		e.seq++
	}
	return ev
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
	base := &Response{
		ID:          e.id,
		Object:      "response",
		CreatedAt:   e.createdAt,
		Status:      "in_progress",
		Model:       e.model,
		Output:      []OutputItem{},
		ServiceTier: e.serviceTier,
	}
	*out = append(*out,
		e.stamp(&StreamEvent{Type: "response.created", Response: base}),
		e.stamp(&StreamEvent{Type: "response.in_progress", Response: base}),
	)
}

func (e *streamEncoder) openBlock(blockIdx int, bt ir.ContentType, ev ir.StreamEvent, out *[]any) *activeBlock {
	if ab, ok := e.blocks[blockIdx]; ok {
		return ab
	}
	outIdx := e.nextOutIdx
	e.nextOutIdx++
	var ts *ir.ToolSessionState
	if e.opts != nil {
		ts = e.opts.ToolState
	}
	ns, resolvedName := ts.ResolveToolName("", ev.ToolName)
	ab := &activeBlock{
		outputIndex: outIdx,
		blockType:   bt,
		callID:      ev.ToolCallID,
		toolName:    resolvedName,
		namespace:   ns,
		isCustom:    ev.ToolIsCustom || ts.IsCustomTool(ev.ToolName) || ts.IsCustomTool(resolvedName),
	}

	switch bt {
	case ir.ContentTypeThinking:
		ab.itemID = "rs_" + strconv.Itoa(outIdx)
		item := &OutputItem{Type: "reasoning", ID: ab.itemID, Status: "in_progress", Summary: []SummaryText{}}
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_item.added", OutputIndex: outIdx, Item: item}),
		)
	case ir.ContentTypeText:
		ab.itemID = "msg_" + strconv.Itoa(outIdx)
		item := &OutputItem{Type: "message", ID: ab.itemID, Status: "in_progress", Role: "assistant", Content: []ContentItem{}}
		part := &ContentItem{Type: "output_text", Text: ""}
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_item.added", OutputIndex: outIdx, Item: item}),
			e.stamp(&StreamEvent{Type: "response.content_part.added", ItemID: ab.itemID, OutputIndex: outIdx, ContentIndex: 0, Part: part}),
		)
	case ir.ContentTypeToolCall:
		ab.itemID = ev.ToolItemID
		if ab.itemID == "" {
			ab.itemID = "fc_" + strconv.Itoa(outIdx)
		}
		itemType := "function_call"
		if ab.isCustom {
			itemType = "custom_tool_call"
		}
		item := &OutputItem{
			Type:      itemType,
			ID:        ab.itemID,
			Status:    "in_progress",
			CallID:    ab.callID,
			Name:      ab.toolName,
			Namespace: ab.namespace,
		}
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_item.added", OutputIndex: outIdx, Item: item}),
		)
	case ir.ContentTypeServerToolUse:
		ab.itemID = ev.ToolCallID
		if ab.itemID == "" {
			ab.itemID = "ws_" + strconv.Itoa(outIdx)
		}
		item := &OutputItem{
			Type:   "web_search_call",
			ID:     ab.itemID,
			Status: "in_progress",
		}
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_item.added", OutputIndex: outIdx, Item: item}),
			e.stamp(&StreamEvent{Type: "response.web_search_call.in_progress", OutputIndex: outIdx, ItemID: ab.itemID}),
			e.stamp(&StreamEvent{Type: "response.web_search_call.searching", OutputIndex: outIdx, ItemID: ab.itemID}),
		)
	}

	e.blocks[blockIdx] = ab
	return ab
}

func (e *streamEncoder) closeBlock(ab *activeBlock, out *[]any) {
	if ab == nil || ab.closed {
		return
	}
	ab.closed = true
	switch ab.blockType {
	case ir.ContentTypeThinking:
		summaryText := ab.buf.String()
		var summaries []SummaryText
		if summaryText != "" {
			summaries = []SummaryText{{Type: "summary_text", Text: summaryText}}
		}
		doneItem := OutputItem{Type: "reasoning", ID: ab.itemID, Status: "completed", Summary: summaries}
		e.output = append(e.output, doneItem)
		if summaryText != "" {
			*out = append(*out,
				e.stamp(&StreamEvent{Type: "response.reasoning_summary_text.done", ItemID: ab.itemID, OutputIndex: ab.outputIndex, SummaryIndex: 0, Text: summaryText}),
			)
		}
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: ab.outputIndex, Item: &doneItem}),
		)
	case ir.ContentTypeText:
		txt := ab.buf.String()
		part := ContentItem{Type: "output_text", Text: txt, Annotations: ab.annotations}
		doneItem := OutputItem{Type: "message", ID: ab.itemID, Status: "completed", Role: "assistant", Content: []ContentItem{part}}
		e.output = append(e.output, doneItem)
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.output_text.done", ItemID: ab.itemID, OutputIndex: ab.outputIndex, ContentIndex: 0, Text: txt}),
			e.stamp(&StreamEvent{Type: "response.content_part.done", ItemID: ab.itemID, OutputIndex: ab.outputIndex, ContentIndex: 0, Part: &part}),
			e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: ab.outputIndex, Item: &doneItem}),
		)
	case ir.ContentTypeToolCall:
		args := ab.buf.String()
		if ab.isCustom {
			doneItem := OutputItem{
				Type:      "custom_tool_call",
				ID:        ab.itemID,
				Status:    "completed",
				CallID:    ab.callID,
				Name:      ab.toolName,
				Namespace: ab.namespace,
				Input:     args,
			}
			e.output = append(e.output, doneItem)
			*out = append(*out,
				e.stamp(&StreamEvent{Type: "response.custom_tool_call_input.done", ItemID: ab.itemID, OutputIndex: ab.outputIndex, Input: args}),
				e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: ab.outputIndex, Item: &doneItem}),
			)
		} else {
			if args == "" {
				args = "{}"
			}
			doneItem := OutputItem{
				Type:      "function_call",
				ID:        ab.itemID,
				Status:    "completed",
				CallID:    ab.callID,
				Name:      ab.toolName,
				Namespace: ab.namespace,
				Arguments: args,
			}
			e.output = append(e.output, doneItem)
			*out = append(*out,
				e.stamp(&StreamEvent{Type: "response.function_call_arguments.done", ItemID: ab.itemID, OutputIndex: ab.outputIndex, Name: ab.toolName, Arguments: args}),
				e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: ab.outputIndex, Item: &doneItem}),
			)
		}
	case ir.ContentTypeServerToolUse:
		var action json.RawMessage
		if raw := strings.TrimSpace(ab.buf.String()); raw != "" && json.Valid([]byte(raw)) {
			action = json.RawMessage(raw)
		}
		doneItem := OutputItem{
			Type:   "web_search_call",
			ID:     ab.itemID,
			Status: "completed",
			Action: action,
		}
		e.output = append(e.output, doneItem)
		*out = append(*out,
			e.stamp(&StreamEvent{Type: "response.web_search_call.completed", OutputIndex: ab.outputIndex, ItemID: ab.itemID}),
			e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: ab.outputIndex, Item: &doneItem}),
		)
	}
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
		if ev.CreatedAt > 0 {
			e.createdAt = ev.CreatedAt
		}
		if ev.ServiceTier != "" {
			e.serviceTier = ev.ServiceTier
		}
		e.mergeUsage(ev.Usage)
		e.ensureStarted(&out)

	case ir.StreamEventBlockStart:
		e.ensureStarted(&out)
		e.openBlock(ev.BlockIndex, ev.BlockType, ev, &out)

	case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
		if ev.Text == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		ab := e.openBlock(ev.BlockIndex, ir.ContentTypeThinking, ev, &out)
		ab.buf.WriteString(ev.Text)
		out = append(out, e.stamp(&StreamEvent{
			Type:         "response.reasoning_summary_text.delta",
			ItemID:       ab.itemID,
			OutputIndex:  ab.outputIndex,
			SummaryIndex: 0,
			Delta:        ev.Text,
		}))

	case ir.StreamEventTextDelta:
		if ev.Text == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		ab := e.openBlock(ev.BlockIndex, ir.ContentTypeText, ev, &out)
		ab.buf.WriteString(ev.Text)
		out = append(out, e.stamp(&StreamEvent{
			Type:         "response.output_text.delta",
			ItemID:       ab.itemID,
			OutputIndex:  ab.outputIndex,
			ContentIndex: 0,
			Delta:        ev.Text,
		}))

	case ir.StreamEventRefusalDelta:
		if ev.Text == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		ab := e.openBlock(ev.BlockIndex, ir.ContentTypeText, ev, &out)
		out = append(out, e.stamp(&StreamEvent{
			Type:         "response.refusal.delta",
			ItemID:       ab.itemID,
			OutputIndex:  ab.outputIndex,
			ContentIndex: 0,
			Delta:        ev.Text,
		}))

	case ir.StreamEventToolCallDelta:
		if ev.ToolArgs == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		bt := ir.ContentTypeToolCall
		if ev.BlockType == ir.ContentTypeServerToolUse {
			bt = ir.ContentTypeServerToolUse
		}
		ab := e.openBlock(ev.BlockIndex, bt, ev, &out)
		ab.buf.WriteString(ev.ToolArgs)
		if ab.blockType == ir.ContentTypeServerToolUse {
			// Responses emits the full web_search action on response.output_item.done rather than delta chunks.
			return out, nil
		}
		evType := "response.function_call_arguments.delta"
		if ab.isCustom {
			evType = "response.custom_tool_call_input.delta"
		}
		out = append(out, e.stamp(&StreamEvent{
			Type:        evType,
			ItemID:      ab.itemID,
			OutputIndex: ab.outputIndex,
			Delta:       ev.ToolArgs,
		}))

	case ir.StreamEventCitationDelta:
		if ev.Citation == nil || ev.Citation.URL == "" {
			return nil, nil
		}
		e.ensureStarted(&out)
		ab := e.openBlock(ev.BlockIndex, ir.ContentTypeText, ev, &out)
		anns := encodeAnnotations([]ir.Citation{*ev.Citation})
		if len(anns) > 0 {
			annIdx := len(ab.annotations)
			ab.annotations = append(ab.annotations, anns[0])
			out = append(out, e.stamp(&StreamEvent{
				Type:            "response.output_text.annotation.added",
				ItemID:          ab.itemID,
				OutputIndex:     ab.outputIndex,
				ContentIndex:    0,
				AnnotationIndex: annIdx,
				Annotation:      &anns[0],
			}))
		}

	case ir.StreamEventMediaDelta:
		if ev.Media == nil || ev.Media.Data == "" {
			return nil, nil
		}
		if ev.BlockType == ir.ContentTypeImage {
			e.ensureStarted(&out)
			outIdx := e.nextOutIdx
			e.nextOutIdx++
			format := "png"
			if ev.Media.MediaType != "" {
				if _, after, ok := strings.Cut(ev.Media.MediaType, "/"); ok && after != "" {
					format = after
				}
			}
			itemID := "ig_" + strconv.Itoa(outIdx)
			added := &OutputItem{Type: "image_generation_call", ID: itemID, Status: "in_progress"}
			done := OutputItem{
				Type:         "image_generation_call",
				ID:           itemID,
				Status:       "completed",
				Result:       ev.Media.Data,
				OutputFormat: format,
			}
			e.output = append(e.output, done)
			out = append(out,
				e.stamp(&StreamEvent{Type: "response.output_item.added", OutputIndex: outIdx, Item: added}),
				e.stamp(&StreamEvent{Type: "response.output_item.done", OutputIndex: outIdx, Item: &done}),
			)
		}

	case ir.StreamEventBlockStop:
		if ab, ok := e.blocks[ev.BlockIndex]; ok {
			e.closeBlock(ab, &out)
		}

	case ir.StreamEventUsage:
		e.mergeUsage(ev.Usage)

	case ir.StreamEventMessageDelta:
		if ev.StopReason != ir.StopReasonUnknown {
			e.stopReason = ev.StopReason
		}
		e.mergeUsage(ev.Usage)

	case ir.StreamEventError:
		e.ensureStarted(&out)
		msg := "stream error"
		code := ""
		if ev.Error != nil {
			msg = ev.Error.Message
			code = ev.Error.Code
		}
		e.finalized = true
		out = append(out, e.stamp(&StreamEvent{
			Type:    "error",
			Code:    code,
			Message: msg,
		}))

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
	// Fast path for steady-state deltas when stream and target block are already open.
	if e.started {
		if ab, ok := e.blocks[ev.BlockIndex]; ok {
			switch ev.Type {
			case ir.StreamEventTextDelta:
				if ev.Text == "" {
					return nil, nil
				}
				ab.buf.WriteString(ev.Text)
				e.scratchEv = StreamEvent{
					Type:         "response.output_text.delta",
					ItemID:       ab.itemID,
					OutputIndex:  ab.outputIndex,
					ContentIndex: 0,
					Delta:        ev.Text,
				}
				e.stamp(&e.scratchEv)
				b, err := codec.Marshal(&e.scratchEv)
				if err != nil {
					return nil, err
				}
				return []protocol.StreamFrame{{Event: e.scratchEv.Type, Data: b}}, nil

			case ir.StreamEventThinkingDelta, ir.StreamEventThinkingSummaryDelta:
				if ev.Text == "" {
					return nil, nil
				}
				ab.buf.WriteString(ev.Text)
				e.scratchEv = StreamEvent{
					Type:         "response.reasoning_summary_text.delta",
					ItemID:       ab.itemID,
					OutputIndex:  ab.outputIndex,
					SummaryIndex: 0,
					Delta:        ev.Text,
				}
				e.stamp(&e.scratchEv)
				b, err := codec.Marshal(&e.scratchEv)
				if err != nil {
					return nil, err
				}
				return []protocol.StreamFrame{{Event: e.scratchEv.Type, Data: b}}, nil

			case ir.StreamEventToolCallDelta:
				if ev.ToolArgs == "" {
					return nil, nil
				}
				ab.buf.WriteString(ev.ToolArgs)
				if ab.blockType == ir.ContentTypeServerToolUse {
					return nil, nil
				}
				evType := "response.function_call_arguments.delta"
				if ab.isCustom {
					evType = "response.custom_tool_call_input.delta"
				}
				e.scratchEv = StreamEvent{
					Type:        evType,
					ItemID:      ab.itemID,
					OutputIndex: ab.outputIndex,
					Delta:       ev.ToolArgs,
				}
				e.stamp(&e.scratchEv)
				b, err := codec.Marshal(&e.scratchEv)
				if err != nil {
					return nil, err
				}
				return []protocol.StreamFrame{{Event: e.scratchEv.Type, Data: b}}, nil
			}
		}
	}

	items, err := e.EncodeEvent(c, ev)
	if err != nil {
		return nil, err
	}
	return marshalStreamEvents(items)
}

func (e *streamEncoder) Finalize(_ *protocol.ConvertContext) ([]any, error) {
	if e.finalized {
		return nil, nil
	}
	e.finalized = true

	var out []any
	e.ensureStarted(&out)

	for i := 0; i < e.nextOutIdx; i++ {
		for _, ab := range e.blocks {
			if ab.outputIndex == i && !ab.closed {
				e.closeBlock(ab, &out)
			}
		}
	}

	evType := "response.completed"
	status := "completed"
	var incomplete *IncompleteDetails
	if e.stopReason == ir.StopReasonMaxTokens || e.stopReason == ir.StopReasonIncomplete {
		evType = "response.incomplete"
		status = "incomplete"
		incomplete = &IncompleteDetails{Reason: "max_output_tokens"}
	} else if e.stopReason == ir.StopReasonContentFilter {
		evType = "response.incomplete"
		status = "incomplete"
		incomplete = &IncompleteDetails{Reason: "content_filter"}
	}

	var u *Usage
	if e.hasUsage {
		u = encodeUsage(&e.usage)
	}
	outputCopy := make([]OutputItem, len(e.output))
	copy(outputCopy, e.output)

	finalResp := &Response{
		ID:                e.id,
		Object:            "response",
		CreatedAt:         e.createdAt,
		Status:            status,
		Model:             e.model,
		Output:            outputCopy,
		Usage:             u,
		IncompleteDetails: incomplete,
		ServiceTier:       e.serviceTier,
	}
	out = append(out, e.stamp(&StreamEvent{
		Type:     evType,
		Response: finalResp,
	}))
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
