package gemini

import (
	"bytes"
	"fmt"
	"strconv"
	"sync"

	"github.com/qwqzy/relayx/codec"
	"github.com/qwqzy/relayx/ir"
	"github.com/qwqzy/relayx/protocol"
)

type streamDecoder struct {
	opts        *protocol.Options
	started     bool
	finished    bool
	hasToolCall bool
	nextBlock   int
	thinkBlock  int // -1 if closed
	textBlock   int // -1 if closed
	toolSeq     int
	chunk       StreamChunk
	eventBuf    []ir.StreamEvent
}

var streamDecoderPool = sync.Pool{
	New: func() any {
		return &streamDecoder{
			thinkBlock: -1,
			textBlock:  -1,
			eventBuf:   make([]ir.StreamEvent, 0, 8),
		}
	},
}

func (a *Adapter) NewStreamDecoder(opts *protocol.Options) protocol.StreamDecoder {
	d := streamDecoderPool.Get().(*streamDecoder)
	d.opts = opts
	d.started = false
	d.finished = false
	d.hasToolCall = false
	d.nextBlock = 0
	d.thinkBlock = -1
	d.textBlock = -1
	d.toolSeq = 0
	return d
}

func (d *streamDecoder) Release() {
	d.opts = nil
	d.chunk = StreamChunk{}
	clear(d.eventBuf)
	d.eventBuf = d.eventBuf[:0]
	streamDecoderPool.Put(d)
}

func (d *streamDecoder) DecodeChunkBytes(c *protocol.ConvertContext, data []byte) ([]ir.StreamEvent, error) {
	d.chunk = StreamChunk{}
	if err := codec.Unmarshal(data, &d.chunk); err != nil {
		return nil, fmt.Errorf("gemini: unmarshal stream chunk: %w", err)
	}
	return d.DecodeChunk(c, &d.chunk)
}

func (d *streamDecoder) DecodeChunk(_ *protocol.ConvertContext, v any) ([]ir.StreamEvent, error) {
	chunk, ok := v.(*StreamChunk)
	if !ok || chunk == nil {
		return nil, fmt.Errorf("gemini: expected *gemini.StreamChunk, got %T", v)
	}

	clear(d.eventBuf)
	events := d.eventBuf[:0]

	if !d.started {
		d.started = true
		model := chunk.ModelVersion
		if model == "" && d.opts != nil {
			model = d.opts.StreamModel
		}
		events = append(events, ir.StreamEvent{
			Type:  ir.StreamEventMessageStart,
			ID:    chunk.ResponseID,
			Model: model,
		})
	}

	if len(chunk.Error) > 0 {
		events = append(events, ir.StreamEvent{
			Type:  ir.StreamEventError,
			Error: &ir.StreamError{Message: string(chunk.Error)},
		})
	}

	for _, cand := range chunk.Candidates {
		if cand.Content != nil {
			for _, p := range cand.Content.Parts {
				switch {
				case p.Thought:
					if d.thinkBlock < 0 {
						d.thinkBlock = d.nextBlock
						d.nextBlock++
						events = append(events, ir.StreamEvent{
							Type:           ir.StreamEventBlockStart,
							CandidateIndex: cand.Index,
							BlockIndex:     d.thinkBlock,
							BlockType:      ir.ContentTypeThinking,
						})
					}
					if p.Text != "" {
						events = append(events, ir.StreamEvent{
							Type:           ir.StreamEventThinkingDelta,
							CandidateIndex: cand.Index,
							BlockIndex:     d.thinkBlock,
							Text:           p.Text,
						})
					}
					if p.ThoughtSignature != "" {
						events = append(events, ir.StreamEvent{
							Type:           ir.StreamEventSignatureDelta,
							CandidateIndex: cand.Index,
							BlockIndex:     d.thinkBlock,
							Signature:      p.ThoughtSignature,
						})
					}

				case p.FunctionCall != nil:
					d.hasToolCall = true
					events = d.closeTextAndThink(cand.Index, events)
					blockIdx := d.nextBlock
					d.nextBlock++
					d.toolSeq++
					callID := p.FunctionCall.ID
					if callID == "" {
						callID = "call_gemini_" + strconv.Itoa(d.toolSeq)
					}
					args := "{}"
					if len(p.FunctionCall.Args) > 0 {
						args = string(bytes.TrimSpace(p.FunctionCall.Args))
					}
					events = append(events,
						ir.StreamEvent{
							Type:           ir.StreamEventBlockStart,
							CandidateIndex: cand.Index,
							BlockIndex:     blockIdx,
							BlockType:      ir.ContentTypeToolCall,
							ToolCallID:     callID,
							ToolName:       p.FunctionCall.Name,
							Signature:      p.ThoughtSignature,
						},
						ir.StreamEvent{
							Type:           ir.StreamEventToolCallDelta,
							CandidateIndex: cand.Index,
							BlockIndex:     blockIdx,
							ToolCallID:     callID,
							ToolArgs:       args,
						},
						ir.StreamEvent{
							Type:           ir.StreamEventBlockStop,
							CandidateIndex: cand.Index,
							BlockIndex:     blockIdx,
							BlockType:      ir.ContentTypeToolCall,
						},
					)

				case p.InlineData != nil:
					ct := mimeToContentType(p.InlineData.MIMEType)
					events = append(events, ir.StreamEvent{
						Type:           ir.StreamEventMediaDelta,
						CandidateIndex: cand.Index,
						BlockType:      ct,
						Media: &ir.MediaSource{
							Type:      ir.MediaSourceBase64,
							MediaType: p.InlineData.MIMEType,
							Data:      p.InlineData.Data,
							Filename:  p.InlineData.DisplayName,
						},
					})

				case p.Text != "":
					if d.thinkBlock >= 0 {
						events = append(events, ir.StreamEvent{
							Type:           ir.StreamEventBlockStop,
							CandidateIndex: cand.Index,
							BlockIndex:     d.thinkBlock,
							BlockType:      ir.ContentTypeThinking,
						})
						d.thinkBlock = -1
					}
					if d.textBlock < 0 {
						d.textBlock = d.nextBlock
						d.nextBlock++
						events = append(events, ir.StreamEvent{
							Type:           ir.StreamEventBlockStart,
							CandidateIndex: cand.Index,
							BlockIndex:     d.textBlock,
							BlockType:      ir.ContentTypeText,
						})
					}
					events = append(events, ir.StreamEvent{
						Type:           ir.StreamEventTextDelta,
						CandidateIndex: cand.Index,
						BlockIndex:     d.textBlock,
						Text:           p.Text,
					})
				}
			}
		}

		if gm := decodeGrounding(cand.GroundingMetadata); gm != nil {
			for i := range gm.Citations {
				cit := gm.Citations[i]
				events = append(events, ir.StreamEvent{
					Type:           ir.StreamEventCitationDelta,
					CandidateIndex: cand.Index,
					BlockIndex:     max(d.textBlock, 0),
					Citation:       &cit,
				})
			}
		}

		if cand.FinishReason != "" {
			events = d.closeTextAndThink(cand.Index, events)
			stop := mapFinishReasonToIR(cand.FinishReason, d.hasToolCall)
			events = append(events, ir.StreamEvent{
				Type:           ir.StreamEventMessageDelta,
				CandidateIndex: cand.Index,
				StopReason:     stop,
			})
			d.finished = true
		}
	}

	if chunk.UsageMetadata != nil {
		events = append(events, ir.StreamEvent{
			Type:  ir.StreamEventUsage,
			Usage: decodeUsage(chunk.UsageMetadata),
		})
	}

	d.eventBuf = events
	return events, nil
}

func (d *streamDecoder) Finalize(_ *protocol.ConvertContext) ([]ir.StreamEvent, error) {
	if !d.started {
		return nil, nil
	}
	clear(d.eventBuf)
	events := d.eventBuf[:0]
	events = d.closeTextAndThink(0, events)
	if !d.finished {
		stop := ir.StopReasonEndTurn
		if d.hasToolCall {
			stop = ir.StopReasonToolUse
		}
		events = append(events, ir.StreamEvent{
			Type:       ir.StreamEventMessageDelta,
			StopReason: stop,
		})
		d.finished = true
	}
	events = append(events, ir.StreamEvent{Type: ir.StreamEventMessageStop})
	d.eventBuf = events
	return events, nil
}

func (d *streamDecoder) closeTextAndThink(candIdx int, events []ir.StreamEvent) []ir.StreamEvent {
	if d.thinkBlock >= 0 {
		events = append(events, ir.StreamEvent{
			Type:           ir.StreamEventBlockStop,
			CandidateIndex: candIdx,
			BlockIndex:     d.thinkBlock,
			BlockType:      ir.ContentTypeThinking,
		})
		d.thinkBlock = -1
	}
	if d.textBlock >= 0 {
		events = append(events, ir.StreamEvent{
			Type:           ir.StreamEventBlockStop,
			CandidateIndex: candIdx,
			BlockIndex:     d.textBlock,
			BlockType:      ir.ContentTypeText,
		})
		d.textBlock = -1
	}
	return events
}
